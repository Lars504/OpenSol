"""Self-tests of vortices and persistent currents on superfluid films: drift, energy and angular momentum against closed
forms, a current around a hole, the splitting of waves on a disk (plane and outline), pairs in motion, refusals."""
# Uniform film, D = rho_s d, kappa = h / m4, a0 = core radius. One vortex (quantum 1):
#   disk of radius R, at r0:       v_phi = kappa / (2 pi (R^2 / r0 - r0)), turns with Omega = kappa / (2 pi (R^2 - r0^2)),
#                                  E = kappa^2 D / (4 pi) ln((R^2 - r0^2) / (R a0)),   L_z = kappa D (R^2 - r0^2) / 2
#   centre of a square of side a:  E = kappa^2 D / (4 pi) ln(c / a0), c = 4 sqrt(pi) a / Gamma(1/4)^2 (conformal radius)
#   rings around the axis, N quanta on a < r < b of the top face:   L_z = N kappa D (b^2 - a^2) / 2
#   ring a < r < b, N quanta around the hole:  E = (N kappa)^2 D ln(b / a) / (4 pi),   L_z = N kappa D (b^2 - a^2) / 2
# A pair of opposite vortices at the distance s far from edges moves at kappa / (2 pi s) across its line; with the friction
# a both approach the other at a times that speed: s^2 = s0^2 - 2 a kappa t / pi.
# One vortex with the friction a on the disk: r' = a v_phi(r), so from r0 to r1 it takes 2 pi / (a kappa) x
# (R^2 ln(r1 / r0) - (r1^2 - r0^2) / 2) and turns by ln(r1 / r0) / a.
# Light with d omega = G <h> (mean with the weight g = exp(-2 r^2 / w^2)) sees the dent of a vortex in the middle of a disk at
# rest: to first order -int y P dA, P = w_m kappa^2 / (8 pi^2 r^2) outside a0 (hollow core; w_m = d(rho_s d) / dd), with
# (3 alpha rho / d^4 - sigma lap) y = G g / int g - const., int y dA = 0. For R = 2 um, w = 0.8 um, d = 10 nm, rho_s = rho,
# |G| / 2 pi = 1 GHz per nm this is 7.339 MHz. The film law makes the dent, 1 nm deep, less deep than that: the same radial equation
# -alpha / h^3 + P / rho - (sigma / rho) lap h = const. solved in full (finite volumes, 6000 rings even in ln r from 0.2
# Angstrom on, 12000 the same to 1e-7, volume kept) gives 7.146 MHz (_DENTED).
# A vortex that turns at r0 is x > c for the share arccos(c / r0) / pi of a turn.
# Waves J_1(k r) of a disk, x = k R, J_1'(x) = 0: int_0^x J_1^2 dt / t = (1 - J_0^2 - J_1^2) / 2, int_0^x J_1^2 t dt =
# (x^2 - 1) J_1^2 / 2, J_0 = J_1 / x.
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import ATOMIC_MASS_UNIT, PLANCK, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec

CIRCULATION_QUANTUM = PLANCK / (4.002603254 * ATOMIC_MASS_UNIT)             # h / m4 as in laws
_PHYSICS, _FLAT, _OUTLINE = 'film', 'superfluid_film', 'superfluid_film_axisymmetric'
_RHO, _FRACTION, _ALPHA, _THICKNESS, _RADIUS, _CORE = 145.0, 0.9, 2.6e-24, 10e-9, 20e-6, 1e-10
_TYPED = {'helium_properties': 'typed', 'helium_density': _RHO, 'helium_surface_tension': 3.5e-4,
          'superfluid_fraction': _FRACTION, 'temperature': 0.5, 'gravity': 0.0, 'mean_thickness': _THICKNESS}
_MASS = _FRACTION * _RHO * _THICKNESS                                       # D [kg/m^2]
_ENERGY = CIRCULATION_QUANTUM ** 2 * _MASS / (4.0 * math.pi)                # [J]
_SIDE = 2.2 * _RADIUS                                                       # of the drawing
_MIDDLE = 0.5 * _SIDE


def _spec(title, features, study, geometry, dx, film, physics_type=_FLAT, size=(_SIDE, _SIDE), settings=None, **coated):
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        physics=[PhysicsSpec(_PHYSICS, physics_type, settings={**_TYPED, **(settings or {})}, features=[
            FeatureSpec('coating', 'film', [film], {'alpha_vdw': _ALPHA, **coated}), *features])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=dx)],
        solver_defaults=cpu_defaults(), study=study)


def _still() -> StudySpec:
    return StudySpec(type=STATIONARY_STUDY)


def _circle(name, radius) -> GeometrySpec:
    return GeometrySpec(name, 'circle', {'cx': _MIDDLE, 'cy': _MIDDLE, 'r': radius})


def _square() -> GeometrySpec:
    low, high = _MIDDLE - _RADIUS, _MIDDLE + _RADIUS
    return GeometrySpec('square', 'rectangle', {'x0': low, 'y0': low, 'x1': high, 'y1': high})


def _vortex(name, x, y=0.0, quanta=1) -> FeatureSpec:
    """At (x, y) from the middle of the drawing."""
    return FeatureSpec(name, 'vortex', [], {'positions': [[_MIDDLE + x, _MIDDLE + y]], 'quantum_number': quanta})


def _tables() -> list:
    return [FeatureSpec('list', 'vortex_table'), FeatureSpec('flow', 'flow_table')]


def _cell(results, feature, column, row=0) -> float:
    table = results.result(_PHYSICS, feature)
    return float(table['rows'][row][table['columns'].index(column)])


# ---- superfluid_film_vortex_flow ----
_PLACE = 0.5 * _RADIUS
_TURNS = CIRCULATION_QUANTUM / (2.0 * math.pi * (_RADIUS ** 2 - _PLACE ** 2))      # Omega [rad/s]
_HOLE, _QUANTA = 0.25 * _RADIUS, -3


def _round_spec(sources, post=()):
    """Even film all round a disk of radius R, 0.1 R thick, bare under a post on top."""
    low, high = 0.2 * _RADIUS, 0.3 * _RADIUS
    shapes = [GeometrySpec('disk', 'rectangle', {'x0': 0.0, 'y0': low, 'x1': _RADIUS, 'y1': high})]
    shapes += [GeometrySpec(name, 'rectangle', {'x0': 0.0, 'y0': high, 'x1': _HOLE, 'y1': 0.5 * _RADIUS})
               for name in post]
    rings = [FeatureSpec(f'ring_{number}', 'spread_vortices', [], {'net_quanta': quanta, 'inner_radius': radius})
             for number, (quanta, radius) in enumerate(sources)]
    return _spec('vortices on a film that covers the axis below',
                 [*rings, *(FeatureSpec(f'bare_{name}', 'uncoated_solid', [name]) for name in post), *_tables()],
                 _still(), shapes, 0.1 * _RADIUS, 'disk', _OUTLINE, (1.2 * _RADIUS, 0.5 * _RADIUS),
                 {'wall_curvature': False})


def _flow_specs():
    motion = FeatureSpec('path', 'vortex_motion', [], {'duration': 0.5 * math.pi / _TURNS, 'samples': 4})
    return {
        'disk': _spec('one vortex on a disk', [_vortex('one', _PLACE), *_tables(), motion], _still(),
                      [_circle('disk', _RADIUS)], _RADIUS / 10.0, 'disk'),
        'square': _spec('one vortex on a square', [_vortex('one', 0.0), *_tables()], _still(), [_square()],
                        _RADIUS / 10.0, 'square', settings={'film_ends_at_edge': True}),
        'ring': _spec('persistent current around a hole',
                      [FeatureSpec('current', 'persistent_current', ['post'], {'quantum_number': _QUANTA}), *_tables()],
                      # the subtracted shape is used up by the difference: a copy of it marks the hole
                      _still(), [_circle('disk', _RADIUS), _circle('cut', _HOLE), _circle('post', _HOLE),
                                 GeometrySpec('ring', 'difference', {'base': 'disk', 'subtract': ['cut']})],
                      _RADIUS / 10.0, 'ring'),
        'under_post': _round_spec([(_QUANTA, _PLACE)], ['post']),
        'all_round': _round_spec([(_QUANTA, 0.75 * _RADIUS), (-_QUANTA, _PLACE)])}


def _check_disk(checks, disk):
    """The run 'disk' against the image vortex."""
    room = _RADIUS ** 2 - _PLACE ** 2
    checks.add_relative('drift', _cell(disk, 'list', 'velocity_y'), _TURNS * _PLACE, 2e-3)
    checks.add_bound('no_radial_drift', abs(_cell(disk, 'list', 'velocity_x')), 2e-3 * _TURNS * _PLACE)
    checks.add_relative('edge_distance', _cell(disk, 'list', 'edge_distance'), _RADIUS - _PLACE, 1e-3)
    checks.add_relative('disk_energy', _cell(disk, 'flow', 'kinetic_energy'),
                        _ENERGY * math.log(room / (_RADIUS * _CORE)), 1e-3)
    checks.add_relative('disk_angular_momentum', _cell(disk, 'flow', 'angular_momentum'),
                        0.5 * CIRCULATION_QUANTUM * _MASS * room, 5e-3)
    path = disk.result(_PHYSICS, 'path')
    x, y = (np.asarray(path['series'][name]) - _MIDDLE for name in ('x_1', 'y_1'))
    checks.add_relative('quarter_turn', math.atan2(y[-1], x[-1]), 0.5 * math.pi, 5e-3)
    checks.add_error('circle', float(np.abs(np.hypot(x, y) / _PLACE - 1.0).max()), 2e-3)
    # (R^4 / a^2 - r^2) / (R^2 - r^2) for a film that goes on underneath, a = R / 2 and R / 5
    notes = [disk.result(_PHYSICS, name)['notes'] for name in ('list', 'path')]
    checks.add('rim_note', all(len(own) == 1 and '5 times with a post' in own[0] and '33 times with one' in own[0]
                               for own in notes), notes)


def _check_flow(results_by_name):
    checks = SubChecks()
    _check_disk(checks, results_by_name['disk'])
    square = results_by_name['square']
    conformal = 4.0 * math.sqrt(math.pi) * 2.0 * _RADIUS / math.gamma(0.25) ** 2
    checks.add_relative('square_energy', _cell(square, 'flow', 'kinetic_energy'),
                        _ENERGY * math.log(conformal / _CORE), 1e-3)

    checks.add('no_rim_note', square.result(_PHYSICS, 'list')['notes'] == [])

    ring = results_by_name['ring']
    checks.add_relative('ring_quanta', _cell(ring, 'flow', 'circulation_quanta'), _QUANTA, 1e-12)
    checks.add_relative('ring_energy', _cell(ring, 'flow', 'kinetic_energy'),
                        _ENERGY * _QUANTA ** 2 * math.log(_RADIUS / _HOLE), 2e-3)
    checks.add_relative('ring_angular_momentum', _cell(ring, 'flow', 'angular_momentum'),
                        0.5 * _QUANTA * CIRCULATION_QUANTUM * _MASS * (_RADIUS ** 2 - _HOLE ** 2), 2e-3)
    inner = abs(_QUANTA) * CIRCULATION_QUANTUM / (2.0 * math.pi * _HOLE)
    fastest = _cell(ring, 'flow', 'largest_speed')                           # at the point nearest the hole
    checks.add('ring_speed', 0.8 * inner < fastest < 1.02 * inner, fastest, at_the_hole=inner)

    # no flow around the film where it covers the axis: only between the vortices and the post, or the two rings
    for name, low, high in (('under_post', _HOLE, _PLACE), ('all_round', _PLACE, 0.75 * _RADIUS)):
        results = results_by_name[name]
        checks.add_error(f'{name}_rim', abs(_cell(results, 'flow', 'circulation_quanta')), 0.0)
        checks.add_relative(f'{name}_angular_momentum', _cell(results, 'flow', 'angular_momentum'),
                            -0.5 * _QUANTA * CIRCULATION_QUANTUM * _MASS * (high ** 2 - low ** 2), 5e-3)
    rings = results_by_name['all_round'].session.physics[_PHYSICS].vortices.rings
    checks.add_raises('one_ring_all_round', lambda: rings.require_balance([1, 0]))
    alone = rings.circulation([1, 0])[rings.axis_elements()]                 # a row of the table: none on the axis
    checks.add_error('return_flow', float(np.abs(alone).max()) / CIRCULATION_QUANTUM, 1e-2)
    return checks.result()


# ---- superfluid_film_vortex_splitting: m = 1 waves; four quanta make the splitting large against that of the mesh
_ZERO, _J1 = 1.8411837813, 0.5818652242
_BETWEEN = 75.6e3              # nearer to 38.8 kHz for the wave with the flow, to 112.4 kHz for the one against it
_STRENGTH = 4
# orders of three pairs within 2 %, zeros of J_m', circles where they stand still
_CROWD = ((12, 13.878843, 0), (5, 13.987189, 2), (8, 14.115519, 1))
# a film that warms the solid under it: its operator follows the frequency, 38.8 kHz for the wave
_OFF_TARGET = 20e3
_WARM = (('film_temperature', [], {'entropy': 50.0, 'specific_heat': 100.0}),
         ('evaporation', [], {'latent_heat': 1.5e4, 'vapour_pressure': 1.6}),
         ('substrate_conductance', ['disk'], {'conductance': 1e3, 'conductivity': 1e-3, 'density': 2400.0,
                                              'specific_heat': 0.05}))


# a coated disk whose upper edge is rounded far below the thickness of the film, the lower one sharp
_EDGE, _SMALL, _HIGH = 2e-9, 0.5e-6, 0.1e-6


def _edge_spec():
    across, low, middle, top = _SMALL, _HIGH, 1.5 * _HIGH, 2.0 * _HIGH
    shapes = [GeometrySpec('core', 'rectangle', {'x0': 0.0, 'y0': low, 'x1': 0.6 * across, 'y1': top}),
              GeometrySpec('foot', 'rectangle', {'x0': 0.0, 'y0': low, 'x1': across, 'y1': middle}),
              GeometrySpec('rim', 'rounded_rectangle', {'x0': 0.4 * across, 'y0': low, 'x1': across, 'y1': top,
                                                        'r': _EDGE}),
              GeometrySpec('disk', 'union', {'inputs': ['core', 'foot', 'rim']})]
    return _spec('a vortex on a disk with a thin edge', [FeatureSpec('middle', 'persistent_current'), *_tables()],
                 _still(), shapes, across / 20.0, 'disk', _OUTLINE, (1.3 * across, 3.0 * _HIGH))


def _check_edge(checks, results) -> None:
    """The flow is kappa / (2 pi r) outside a small core, whatever the edge does."""
    from .vortices import CORE_SPEED
    solver = results.session.physics[_PHYSICS]
    vortices, radius = solver.vortices, solver.static_space.radius
    flow = vortices.velocity(solver.static_space)[..., 1] * 2.0 * math.pi * radius / CIRCULATION_QUANTUM
    checks.add_error('edge_flow', float(np.abs(flow - 1.0)[radius > 0.1 * _SMALL].max()), 1e-9)
    share = _cell(results, 'flow', 'largest_speed_over_third_sound')
    checks.add('edge_mach', 0.0 < share <= CORE_SPEED * (1.0 + 1e-6), share)
    # one edge rounded with 2 nm, one sharp: the surface tension thins both alike (1.8 nm at a sharp one, convex_edges)
    space = solver.static_space
    local = space.values_at_quadrature(solver.profile.thickness)
    upper = space.points[..., 1] > 1.5 * _HIGH
    checks.add('edges_thin', bool(1.7e-9 < local[~upper].min() < local[upper].min() < 2.2e-9),
               [float(local[~upper].min()), float(local[upper].min())])
    (name, _, radii, part), = vortices._rings
    vortices._rings = [(name, 100, radii, part)]                              # a core wider than the disk
    try:
        vortices._check_cores(solver.static_space)
        text = ''
    except ValueError as error:
        text = str(error)
    checks.add('too_many_quanta', 'Take fewer quanta' in text, text)


def _splitting_features(sources) -> list:
    return [*sources, FeatureSpec('splitting', 'vortex_splitting')]


def _twin_disks():
    """Two equal disks on one pillar, a ring of flow on top of the upper one. Waves with four crests around decay along
    the pillar: at rest every wave is on both disks, 12 Hz from its partner; the flow splits one of them by 909 Hz."""
    radius, across = 0.5 * _RADIUS, 0.15 * _RADIUS
    bodies = [GeometrySpec(name, 'rectangle', {'x0': 0.0, 'y0': low * radius, 'x1': size, 'y1': high * radius})
              for name, size, low, high in (('disk', radius, 0.3, 0.4), ('pillar', across, 0.4, 0.6),
                                            ('upper', radius, 0.6, 0.7))]
    rings = [FeatureSpec(name, 'spread_vortices', [], {'net_quanta': quanta, 'inner_radius': place * radius})
             for name, quanta, place in (('outer', 10, 0.95), ('inner', -10, 0.5))]
    spec = _spec('splitting on one of two equal disks', _splitting_features(rings),
                 StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 2}), bodies, radius / 20.0, 'disk',
                 _OUTLINE, (1.4 * radius, radius), {'azimuthal_order': 4})
    spec.physics[0].features[0].selection = [body.name for body in bodies]
    return spec


def _splitting_specs():
    def disk(sources, count=2, target=0.0, size=12.0):
        return _spec('splitting of the waves on a disk', _splitting_features(sources),
                     StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': count}), [_circle('disk', _RADIUS)],
                     _RADIUS / size, 'disk', settings={'target_frequency': target})

    def outline(features, **settings):
        return _spec('splitting of ring waves', features,
                     StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
                     [GeometrySpec('disk', 'rectangle', {'x0': 0.0, 'y0': 0.2 * _RADIUS, 'x1': _RADIUS,
                                                         'y1': 0.3 * _RADIUS})],
                     _RADIUS / 20.0, 'disk', _OUTLINE, (1.4 * _RADIUS, 0.6 * _RADIUS),
                     {'azimuthal_order': 1, **settings}, coat_top=True, coat_side=False, coat_underside=False)

    def warm(quanta):
        current = FeatureSpec('middle', 'persistent_current', [], {'quantum_number': quanta})
        return outline([*_splitting_features([current]),
                        *(FeatureSpec(name, name, selection, params) for name, selection, params in _WARM),
                        FeatureSpec('losses', 'loss_table')], temperature=1.2, target_frequency=_OFF_TARGET)
    # a vortex on a pinning site is one like any other for the waves
    two = [_vortex('middle', 0.0, quanta=-_STRENGTH), FeatureSpec('halfway', 'pin_site', [], {
        'positions': [[_MIDDLE + _PLACE, _MIDDLE]], 'radius': 1e-7, 'depth': 1e-21, 'occupied_quanta': -_STRENGTH}),
        FeatureSpec('resonances', 'resonance_table')]
    path = FeatureSpec('path', 'vortex_motion', [], {'duration': 1.5e-3, 'samples': 3})

    def wave(zero):
        """Frequency [Hz] of J_m(zero r / R) at rest."""
        k = zero / _RADIUS
        stiffness = 3.0 * _ALPHA / _THICKNESS ** 4 + 3.5e-4 / _RHO * k ** 2
        return math.sqrt(_FRACTION * _THICKNESS * stiffness) * k / (2.0 * math.pi)
    # the splittings of the crowd typed as measured, without sign: how many quanta sit at the two places?
    typed = [[2 * place + 1, abs(_two_places(order, zero / _RADIUS)), 0.5]
             for place, (order, zero, _) in enumerate(_CROWD)]
    counted = FeatureSpec('count', 'vortex_count', [], {
        'measured_splittings': typed, 'positions': [[_MIDDLE, _MIDDLE], [_MIDDLE + _PLACE, _MIDDLE]]})
    plan = FeatureSpec('count', 'vortex_count')
    return {'none': disk([], 3), 'edge': _edge_spec(), 'two': disk([*two, path, plan]),
            'crowd': disk([*two, counted], 6, wave(_CROWD[0][1]), 10.0),
            'crossing': disk([_vortex('off', 0.72 * _RADIUS, quanta=-10), FeatureSpec('resonances', 'resonance_table')],
                             3, wave(5.325), 8.0),
            'outline': outline(_splitting_features([
                FeatureSpec('middle', 'persistent_current', [], {'quantum_number': _STRENGTH}),
                FeatureSpec('halfway', 'spread_vortices', [], {'net_quanta': _STRENGTH, 'inner_radius': _PLACE})]),
                target_frequency=_BETWEEN),
            'twins': _twin_disks(), 'warm': warm(_STRENGTH), 'warm_back': warm(-_STRENGTH)}


def _two_places(order, k) -> float:
    """Splitting [Hz] by the vortices in the middle and halfway out."""
    from .vortices import disk_splitting
    return -sum(disk_splitting(order, k, _RADIUS, place, _STRENGTH, _FRACTION) for place in (0.0, _PLACE))


def _all_pairs(results) -> list:
    """Per pair, lowest first: source kind and number -> row (dict)."""
    table, pairs = results.result(_PHYSICS, 'splitting'), {}
    for row in (dict(zip(table['columns'], row)) for row in table['rows']):
        pairs.setdefault(row['frequency_at_rest'], {})[row['source'], row['number']] = row
    return [pairs[frequency] for frequency in sorted(pairs)]


def _lowest_pair(results) -> dict:
    return _all_pairs(results)[0]


def _check_crowd(checks, results) -> None:
    """Three pairs of order 5 to 12 within 2 %, each against its own Bessel integral."""
    from .crests import mode_crests
    pairs = _all_pairs(results)
    checks.add('crowd_pairs', len(pairs) == len(_CROWD), len(pairs))
    table = results.result(_PHYSICS, 'resonances')
    waves = [dict(zip(table['columns'], row)) for row in table['rows']]
    for (order, zero, circles), rows in zip(_CROWD, pairs):
        expected = _two_places(order, zero / _RADIUS)
        for name in ('first_order_splitting', 'solved_splitting'):
            value = rows['total', 0][name]
            checks.add_relative(f'crowd_{order}_{name}', math.nan if value is None else value, expected, 5e-3)
        total = rows['total', 0]
        _check_numbers(checks, f'crowd_{order}_numbers', results, total)
        own = [wave for wave in waves if wave['resonance_at_rest'] == total['resonance_at_rest']]
        found = [(wave['crests_around'], wave['node_circles'], wave['solved_splitting'] == total['solved_splitting'],
                  total[{1: 'counter_clockwise_resonance', -1: 'clockwise_resonance'}[wave['running_sense']]]
                  == wave['resonance_number']) for wave in own]
        checks.add(f'crowd_{order}_crests', 
                   total['crests_around'] == order and found == [(order, circles, True, True)] * 2,
                   [total['crests_around'], found])
    # half of the wave with two crests, half with three: no number
    solver = results.session.physics[_PHYSICS]
    x, y = (solver.static_space.dof_points - _MIDDLE).T / _RADIUS
    mixed = mode_crests(solver, ((x ** 2 - y ** 2) / math.sqrt(1.0 / 6.0)
                                 + (x ** 3 - 3.0 * x * y ** 2) / math.sqrt(1.0 / 8.0))[:, None])
    checks.add('mixed_crests', mixed.orders == (None,) and abs(mixed.shares[0] - 0.5) < 0.02, mixed.shares)


def _check_crossing(checks, results) -> None:
    """Orders 4 and 1 (zeros 5.3176 and 5.3314): the vortex mixes the two pairs, which makes 11 % of the splitting of the
    strong one and 60 % of the weak one (nearer than 0.71 R they are no pairs any more). Three waves are asked for, so the partner of one lies behind them."""
    pairs = [(rows['total', 0], rows['vortex', 1]) for rows in _all_pairs(results)]
    checks.add('crossing_pairs', [total['crests_around'] for total, _ in pairs] == [4, 1], len(pairs))
    for total, alone in pairs:
        solved, order = total['solved_splitting'], total['crests_around']
        checks.add_relative(f'crossing_{order}', math.nan if solved is None else solved, total['first_order_splitting'],
                            0.05)
        checks.add_bound(f'crossing_{order}_alone', abs(alone['first_order_splitting'] / (solved or math.nan) - 1.0), 0.1,
                         at_least=True)
    numbers = [(total['counter_clockwise_resonance'], total['clockwise_resonance']) for total, _ in pairs]
    checks.add('crossing_numbers', sorted(number or 0 for pair in numbers for number in pair) == [0, 1, 2, 3], numbers)
    _check_numbers(checks, 'crossing_partners', results, pairs[1][0])
    # what a result warns of reaches the run once
    summary = results.summary()
    (key, texts), = ((key, digest['warnings']) for key, digest in summary['results'].items() if 'warnings' in digest)
    checks.add('warned_once', summary['warnings'].count(f'{key}: {texts[0]}') == len(texts) == 1
               and texts[0].count('single sources together') == 2, summary['warnings'])


def _check_numbers(checks, name, results, row) -> None:
    """The two resonances a row of the splitting table names lie solved_splitting apart in the resonance table."""
    numbers = row['counter_clockwise_resonance'], row['clockwise_resonance']
    first, second = (math.nan if number is None else _cell(results, 'resonances', 'frequency', number - 1)
                     for number in numbers)
    checks.add_relative(name, first - second, row['solved_splitting'] or math.nan, 1e-6, numbers=numbers)


def _check_mixed_pairs(checks) -> None:
    """Pairs of order 3 and 7 and a wave of order 0 at one frequency, handed over in any mixture."""
    from .vortices import FilmVortices
    turning = np.zeros((5, 5), dtype=np.complex128)
    turning[0, 1], turning[2, 3] = 3j, 7j
    turning += turning.conj().T
    flow = turning * np.array([50.0, 50.0, 80.0, 80.0, 0.0])
    mixture = np.linalg.qr(np.random.default_rng(1).standard_normal((5, 5)))[0]
    turning, flow = (mixture.T @ matrix @ mixture for matrix in (turning, flow))
    notes = []
    pairs = FilmVortices._pairs(1e6 * (1.0 + 1e-9 * np.arange(5)), turning, flow, 0.1, notes)
    found = sorted(abs((basis.T @ flow @ basis)[0, 1]) for _, basis in pairs)
    complete = len(found) == 2 and not notes
    checks.add_error('mixed_pairs', float(np.abs(np.array(found) / (150.0, 560.0) - 1.0).max())
                     if complete else math.nan, 1e-3, found=found)


def _check_mixed_rings(checks) -> None:
    """Two waves g apart from their mean, coupled, a flow t on one of them: 2 levels t / 2 +- sqrt(t^2 / 4 + g^2) in one
    sense, with -t in the other; a third wave far away. In any mixture at rest that keeps omega diagonal."""
    from .vortices import FilmVortices
    push, gap = 50.0, 5.0
    turn = np.array([[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, math.sqrt(2.0)]]) / math.sqrt(2.0)
    flow = turn @ np.array([[0.0, 0.0, 0.0], [0.0, push, 3.0], [0.0, 3.0, 7.0]]) @ turn.T
    notes, omega = [], 1e6 + np.array([-gap, gap, 1e4])
    splittings, along, _ = FilmVortices._ring_waves(omega, flow, notes)
    spread = math.sqrt(push ** 2 + 4.0 * gap ** 2)
    expected = np.array([push - spread, 14.0, push + spread])
    checks.add_error('mixed_rings', float(np.abs(np.sort(splittings) - expected).max()), 1e-6,
                     found=splittings.tolist())
    checks.add('mixed_rings_named', len(notes) == 1 and np.array_equal(along[:, 2], [0, 0, 1]),
               notes)
    # an uneven film: orders 1 and 2, the first pair 5 % apart; the last wave has no crests
    coupling = np.zeros((5, 5), dtype=np.complex128)
    coupling[0, 1], coupling[2, 3], coupling[1, 4] = 1j, 2j, 0.2j
    coupling += coupling.conj().T
    found = FilmVortices._far_partners(np.array([1.0, 1.05, 2.0, 2.01, 3.0]), coupling, 0.1,
                                       np.array([False, False, True, True, False]), np.arange(5))
    checks.add('far_partners', found == [(0, 1)], found)
    found = FilmVortices._far_partners(np.array([1.0, 1.05, 2.0, 2.01, 3.0]), coupling, 0.1, np.zeros(5, dtype=bool),
                                       np.array([0]))
    checks.add('far_partner_not_asked_for', not found, found)


def _check_twins(checks, results) -> None:
    """The flow holds one wave on each disk: one split by all of it, one hardly at all, as the two solves find them."""
    rows = [rows['total', 0] for rows in _all_pairs(results)]
    first, solved = (np.array(sorted((math.nan if row[name] is None else row[name] for row in rows), key=abs))
                     for name in ('first_order_splitting', 'solved_splitting'))
    checks.add('twins_rows', len(rows) == 2, len(rows))
    checks.add_error('twins_still', abs(solved[0] / solved[1]), 1e-3)
    checks.add_error('twins_first_order', float(np.abs(first - solved).max() / abs(solved[1])), 1e-3,
                     found=first.tolist(), solved=solved.tolist())
    # the number names the wave of that row: half the splitting away from its frequency at rest (12 Hz: of the partner)
    waves = results.session.physics[_PHYSICS].eigen_solve.resonances
    shifts = [math.nan if row['counter_clockwise_resonance'] is None else
              waves[row['counter_clockwise_resonance'] - 1].frequency - row['frequency_at_rest'] for row in rows]
    checks.add_error('twins_numbers', float(np.max([abs(shift - 0.5 * (row['solved_splitting'] or math.nan))
                                                    for shift, row in zip(shifts, rows)])), 20.0, found=shifts)


def _check_progress(checks, solver) -> None:
    """A resonance solve tells how far it is, and an error raised there (a cancelled study) stops it."""
    told = []

    def listen(fraction, text):
        told.append((fraction, text))
        if len(told) == 3:
            raise InterruptedError
    solver.report_eigen_progress(listen)
    try:
        solver.solve_eigenfrequencies(1)
        stopped = False
    except InterruptedError:
        stopped = True
    finally:
        solver.report_eigen_progress(None)
    checks.add('progress', stopped and 0.0 <= told[0][0] <= told[-1][0] < 1.0 and 'unknowns' in told[0][1], told)


def _check_quiet(checks, solver) -> None:
    """A wave (r / R)^8 moves the film where r^16 is above a thousandth of its largest value."""
    space = solver.space
    level = (space.dof_points[:, 0] / space.dof_points[:, 0].max()) ** 8
    moved = space.radius[solver._moved_elements(SimpleNamespace(eta=level, phi_amplitude=0.0 * level))]
    checks.add_error('quiet_middle', abs(moved.min() / _RADIUS - 1e-3 ** (1.0 / 16.0)), 0.06)


def _check_signal(checks, results, k) -> None:
    """The splitting along the path of the vortices and the map of it, against the integrals at their places."""
    from .vortices import disk_splitting
    path, film = results.result(_PHYSICS, 'path'), results.session.physics[_PHYSICS]
    pair, = (name for name in path['series'] if name.startswith('splitting_'))
    series = {name: np.asarray(values) for name, values in path['series'].items()}
    places = np.stack([np.hypot(series[f'x_{one}'] - _MIDDLE, series[f'y_{one}'] - _MIDDLE) for one in (1, 2)])
    expected = -sum(np.array([disk_splitting(1, k, _RADIUS, place, _STRENGTH, _FRACTION) for place in own])
                    for own in places)
    checks.add_relative('signal_at_the_start', series[pair][0],
                        _lowest_pair(results)['total', 0]['first_order_splitting'], 5e-3)
    checks.add_error('signal_on_the_way', float(np.abs(series[pair] / expected - 1.0).max()), 5e-3,
                     places=(places / _RADIUS).tolist())
    checks.add_bound('signal_changes', float(np.ptp(expected) / abs(expected[0])), 0.02, at_least=True)
    points = _MIDDLE + _RADIUS * np.array([[0.0, 0.0], [0.3, 0.0], [0.0, -0.6], [0.6, 0.6]])
    flow, response = film.vortices.flow, film.vortices.response
    shown = flow.interpolate(response.pair_map(int(pair.split('_')[1])), *flow.locate(points))
    formula = [disk_splitting(1, k, _RADIUS, place, 1, _FRACTION) for place in np.hypot(*(points - _MIDDLE).T)]
    checks.add_error('map', float(np.abs(shown / formula - 1.0).max()), 5e-3)


def _check_count(checks, two, crowd) -> None:
    """vortex_count. Even over a disk a quantum splits m crests by m kappa (rho_s / rho) / (2 pi^2 R^2) in the mean, for
    any shape along the radius; the error it tells against vortices at random places."""
    from ...fem.quadrature import gauss_line
    from .vortex_count import Signals, estimated
    from .vortices import disk_splitting
    per_crest = CIRCULATION_QUANTUM * _FRACTION / (2.0 * math.pi ** 2 * _RADIUS ** 2)
    checks.add_relative('count_mean', _cell(two, 'count', 'signal'), per_crest, 1e-3)
    t, weights = gauss_line(19)
    square = sum(weight * 2.0 * place * disk_splitting(1, _ZERO / _RADIUS, _RADIUS, place * _RADIUS, 1, _FRACTION) ** 2
                 for place, weight in zip(t, weights))
    checks.add_relative('count_spread', _cell(two, 'count', 'signal_spread'), math.sqrt(square - per_crest ** 2), 1e-2)

    table = crowd.result(_PHYSICS, 'count')
    checks.add_error('count_at_known_places', abs(table['net_number'] - 2 * _STRENGTH), 3.0 * table['net_number_error'],
                     told=table['net_number_error'], fits=table['chi_squared_chance'])
    checks.add_bound('count_error', table['net_number_error'], 0.1)
    checks.add_bound('count_fits', table['chi_squared_chance'], 0.01, at_least=True)

    # three vortices one way and one back at random places of the disk, a thousand times, 1 Hz of noise, exact signals
    film = crowd.session.physics[_PHYSICS]
    space, share = film.vortices.flow.space, film.vortices.flow.space.weights.ravel()
    maps = np.stack([space.values_at_quadrature(film.vortices.response.pair_map(number)).ravel()
                     for number in (1, 3, 5)])
    signals, random, senses = Signals.over(maps, share), np.random.default_rng(3), np.array([1.0, 1.0, 1.0, -1.0])
    places = random.choice(len(share), (1000, 4), p=share / share.sum())
    values = maps[:, places].transpose(1, 2, 0)                                              # (tries, vortices, waves)
    splittings = np.einsum('v,tvk->tk', senses, values) + random.standard_normal((len(values), 3))
    found = [estimated(own, signals, np.ones(3), 0.0, total=4.0) for own in splittings]
    apart = np.array([(own.number - 2.0) / own.error for own in found])
    checks.add_relative('count_scatter', math.sqrt((apart ** 2).mean()), 1.0, 0.08, mean=float(apart.mean()))


def _check_splitting(results_by_name):
    from .vortices import disk_splitting
    checks = SubChecks()
    k = _ZERO / _RADIUS
    middle, halfway = (disk_splitting(1, k, _RADIUS, place, _STRENGTH, _FRACTION) for place in (0.0, _PLACE))
    above = 0.5 * (1.0 - (_J1 / _ZERO) ** 2 - _J1 ** 2)
    below = 0.5 * (_ZERO ** 2 - 1.0) * _J1 ** 2
    checks.add_relative('formula', middle, _STRENGTH * CIRCULATION_QUANTUM * _FRACTION * above * k ** 2
                        / (2.0 * math.pi ** 2 * below), 1e-7)
    for name, sign, kind in (('two', -1.0, 'vortex'), ('outline', 1.0, None)):
        rows = _lowest_pair(results_by_name[name])
        first, second = (rows[kind or own, number] for own, number in (('current', 1), ('vortices', 2)))
        checks.add_relative(f'{name}_middle', first['first_order_splitting'], sign * middle, 1e-2)
        checks.add_relative(f'{name}_halfway', second['first_order_splitting'], sign * halfway, 2e-2)
        total = rows['total', 0]
        checks.add_relative(f'{name}_first_order', total['first_order_splitting'], sign * (middle + halfway), 2e-2)
        solved = total['solved_splitting']
        checks.add(f'{name}_both_waves_found', solved is not None, solved)
        if solved is not None:
            checks.add_relative(f'{name}_solved', solved, total['first_order_splitting'], 1e-2)
        if name == 'outline':                  # its partner comes from another solve
            checks.add('outline_number', total['counter_clockwise_resonance'] == 1
                       and total['clockwise_resonance'] is None)
        else:
            _check_numbers(checks, f'{name}_numbers', results_by_name[name], total)
    # two modes asked for: one pair, no word about the extra modes behind it
    table = results_by_name['two'].result(_PHYSICS, 'splitting')
    checks.add('only_the_pair_asked_for', len(_all_pairs(results_by_name['two'])) == 1 and not table['warnings'],
               table['warnings'])
    _check_signal(checks, results_by_name['two'], k)
    _check_edge(checks, results_by_name['edge'])
    _check_crowd(checks, results_by_name['crowd'])
    _check_crossing(checks, results_by_name['crossing'])
    _check_count(checks, results_by_name['two'], results_by_name['crowd'])
    _check_mixed_pairs(checks)
    _check_mixed_rings(checks)
    _check_twins(checks, results_by_name['twins'])
    _check_quiet(checks, results_by_name['outline'].session.physics[_PHYSICS])
    _check_progress(checks, results_by_name['twins'].session.physics[_PHYSICS])
    # the partner wave is solved like the first one: which of the two the study asked for makes no difference
    there, back = (_lowest_pair(results_by_name[name])['total', 0]['solved_splitting']
                   for name in ('warm', 'warm_back'))
    checks.add_relative('warm_solid_both_ways', there, -back, 1e-6)
    other = _cell(results_by_name['warm'], 'losses', 'q_other')              # the table reads the film of the study
    checks.add('losses_beside_splitting', math.isinf(other), other)
    total = _lowest_pair(results_by_name['none'])['total', 0]
    for name in ('first_order_splitting', 'solved_splitting'):
        value = total[name]
        checks.add_error(f'none_{name}', math.nan if value is None else abs(abs(value) - abs(total['splitting_at_rest']))
                         / total['frequency_at_rest'], 1e-6)
    return checks.result()


# ---- superfluid_film_vortex_pair: + above - on a square, so that the pair moves in +x; 4 ms
_DISTANCE, _FRICTION, _TIME = 4e-6, 0.1, 4e-3


def _pair_specs():
    def pair(friction):
        motion = {'duration': _TIME, 'samples': 4, 'friction': friction, 'capture_distance': 1e-8}
        return _spec('a pair of opposite vortices', [
            _vortex('plus', -8e-6, 0.5 * _DISTANCE, 1), _vortex('minus', -8e-6, -0.5 * _DISTANCE, -1),
            FeatureSpec('path', 'vortex_motion', [], motion)], _still(), [_square()], _RADIUS / 10.0, 'square')
    return {'free': pair(0.0), 'slowed': pair(_FRICTION)}


def _check_pair(results_by_name):
    checks = SubChecks()
    free = results_by_name['free'].result(_PHYSICS, 'path')['series']
    energy = np.asarray(free['kinetic_energy'])
    checks.add_error('energy_kept', float(np.abs(energy / energy[0] - 1.0).max()), 2e-4, values=energy.tolist())
    checks.add_relative('way', free['x_1'][-1] - free['x_1'][0], CIRCULATION_QUANTUM * _TIME / (2.0 * math.pi * _DISTANCE),
                        5e-2)
    result = results_by_name['slowed'].result(_PHYSICS, 'path')
    slowed, times = result['series'], np.asarray(result['x'])
    energy = np.asarray(slowed['kinetic_energy'])
    checks.add('energy_falls', bool((np.diff(energy[:3]) < 0.0).all()), energy.tolist())
    apart = math.hypot(slowed['x_1'][1] - slowed['x_2'][1], slowed['y_1'][1] - slowed['y_2'][1])
    checks.add_relative('approach', apart, math.sqrt(_DISTANCE ** 2 - 2.0 * _FRICTION * CIRCULATION_QUANTUM * times[1]
                                                     / math.pi), 2e-2)
    checks.add('pair_gone', int(slowed['vortices'][-1]) == 0 and [entry['where'] for entry in result['lost']] == ['pair'],
               [entry['where'] for entry in result['lost']])
    checks.add_error('no_flow_left', abs(energy[-1]) / energy[0], 1e-9)
    return checks.result()


# ---- superfluid_film_vortex_paths: the turn of superfluid_film_vortex_flow inside a run in time (the steps end where the
# vortex crosses its solid-body core, about 20 of them; the waves have nothing to do), and a film that a potential linear
# in x makes 18 % thicker on the left and 10 % thinner on the right edge. The lines of constant energy, about D ln((R^2 -
# r^2) / (R a0)), lead outwards there: on the circle of an even film the energy would change by 4 %. With friction a
# vortex winds outwards on the even disk
_TILT = 1.0                                                                  # potential at the right edge [m^2/s^2]


_GRIP, _FAR = 0.5, 0.8 * _RADIUS                                            # friction, distance at the end


def _time_outwards(radius) -> float:
    return (2.0 * math.pi / (_GRIP * CIRCULATION_QUANTUM)
            * (_RADIUS ** 2 * math.log(radius / _PLACE) - 0.5 * (radius ** 2 - _PLACE ** 2)))


def _path_specs():
    eighth = 0.25 * math.pi / _TURNS
    disk, vortex = [_circle('disk', _RADIUS)], _vortex('one', _PLACE)
    run = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': eighth, 'n_snapshots': 1})
    tilt = FeatureSpec('tilt', 'static_load', ['disk'], {'potential': f'{_TILT / _RADIUS!r} * (x - {_MIDDLE!r})'})
    outwards = {'friction': _GRIP, 'duration': _time_outwards(_FAR), 'samples': 2}
    return {
        'in_time': _spec('a vortex in a run in time', [vortex, FeatureSpec('path', 'vortex_motion'),
                                                       FeatureSpec('waves', 'energy_history')],
                         run, disk, _RADIUS / 10.0, 'disk', settings={'time_step': 0.1 * eighth}),
        'tilted': _spec('a vortex on a film of varying thickness',
                        [vortex, tilt, FeatureSpec('path', 'vortex_motion', [], {'duration': eighth, 'samples': 6})],
                        _still(), disk, _RADIUS / 10.0, 'disk'),
        'outwards': _spec('a vortex that friction carries outwards',
                          [vortex, FeatureSpec('path', 'vortex_motion', [], outwards)], _still(), disk, _RADIUS / 10.0,
                          'disk')}


def _check_paths(results_by_name):
    checks, paths = SubChecks(), {}
    for name, results in results_by_name.items():
        path = results.result(_PHYSICS, 'path')
        paths[name] = (np.asarray(path['x']), np.asarray(path['series']['kinetic_energy']),
                       *(np.asarray(path['series'][axis]) - _MIDDLE for axis in ('x_1', 'y_1')))
    times, energy, x, y = paths['in_time']
    checks.add_relative('turn_in_time', math.atan2(y[-1], x[-1]), _TURNS * times[-1], 5e-3)
    checks.add_error('circle_in_time', float(np.abs(np.hypot(x, y) / _PLACE - 1.0).max()), 2e-3)
    waves = np.asarray(results_by_name['in_time'].result(_PHYSICS, 'waves')['values'])
    checks.add_error('film_at_rest', float(np.abs(waves).max()) / energy[0], 1e-12)
    _, energy, x, y = paths['tilted']
    checks.add_error('energy_kept_on_a_slope', float(np.abs(energy / energy[0] - 1.0).max()), 1e-3, values=energy.tolist())
    checks.add_bound('leaves_the_circle', math.hypot(x[-1], y[-1]) / _PLACE, 1.15, at_least=True)
    _, _, x, y = paths['outwards']
    checks.add_relative('distance_with_friction', math.hypot(x[-1], y[-1]), _FAR, 3e-3)
    checks.add_error('turn_with_friction', abs(math.atan2(y[-1], x[-1]) - math.log(_FAR / _PLACE) / _GRIP), 1e-2)
    held = results_by_name['outwards'].result(_PHYSICS, 'path')['held']
    checks.add('not_held', held == [], held)                               # it turns in its own sense, no trap
    return checks.result()


# ---- superfluid_film_vortex_in_light: a small disk under even light that warms it, a vortex whose friction goes as T^6,
# and the shift of a resonance at radius r by the dent of its flow: with u = Omega z x r the pressure of the turning flow is
# rho_s v0^2 / 2 - rho u . v0, and a film without tension answers with y = (w - mean) / (area x rho f), f = 3 alpha / d^4
_DISK_R, _GRIPS, _POWER, _GLOW = 5e-6, 0.05, 6, 2e6                          # R [m], friction, exponent, absorbed [Hz]


_SPOT_R, _DENTED = 2e-6, 7.146e6                                             # [m], [Hz] of the header
_SPOT_TURN = 4.0 * math.pi ** 2 * _SPOT_R ** 2 * (1.0 - 0.4 ** 2) / CIRCULATION_QUANTUM         # [s] a turn at 0.4 R


def _light_specs():
    middle, period = 1.1 * _DISK_R, 6.4e-6
    return {'warm': _spec(
        'a vortex in light', [
            FeatureSpec('one', 'vortex', [], {'positions': [[middle + 0.5 * _DISK_R, middle]]}),
            FeatureSpec('path', 'vortex_motion', [], {'friction': _GRIPS, 'friction_law': f'T ** {_POWER}'}),
            FeatureSpec('warmth', 'film_temperature'),
            FeatureSpec('contact', 'substrate_conductance', ['disk'], {'conductance': 30.0}),
            FeatureSpec('lamp', 'typed_optical_resonance', [], {
                'optical_frequency': 1.934e14, 'shift_per_thickness': -3e18, 'linewidth': 1e8, 'light_profile': '1'}),
            FeatureSpec('g0', 'optomechanical_coupling', [], {'typed_resonance': f'{_PHYSICS}.lamp'}),
            FeatureSpec('hot', 'light_heating', [], {'absorption_rate': _GLOW, 'surface_share': 1.0,
                                                     'surface_heat_to': 'film'}),
            FeatureSpec('laser', 'light_drive', [], {'photon_number': 100.0, 'detuning': 0.0})],
        StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': period, 'n_snapshots': 1}),
        [GeometrySpec('disk', 'circle', {'cx': middle, 'cy': middle, 'r': _DISK_R})], _DISK_R / 6.0, 'disk',
        size=(2.0 * middle, 2.0 * middle), settings={'time_step': period / 20.0, 'temperature': 0.8}),
        'dent': _spot_spec(0.0, 1e-9, 1), 'turns': _spot_spec(0.4 * _SPOT_R, 2.3 * _SPOT_TURN, 3)}


def _spot_spec(place, duration, samples) -> ModelSpec:
    """A vortex beside the middle of a disk under a spot of light, on elements four healing lengths long."""
    middle = 1.1 * _SPOT_R
    return _spec('the dent of a vortex under a spot of light', [
        FeatureSpec('one', 'vortex', [], {'positions': [[middle + place, middle]]}),
        FeatureSpec('path', 'vortex_motion', [], {'duration': duration, 'samples': samples, 'areas': ['right']}),
        FeatureSpec('lamp', 'typed_optical_resonance', [], {
            'optical_frequency': 1.934e14, 'shift_per_thickness': -1e18, 'linewidth': 1e8,
            'light_profile': f'exp(-2 * ((x - {middle}) ** 2 + (y - {middle}) ** 2) / (0.8 * um) ** 2)'}),
        FeatureSpec('g0', 'optomechanical_coupling', [], {'typed_resonance': f'{_PHYSICS}.lamp'})],
        _still(), [GeometrySpec('disk', 'circle', {'cx': middle, 'cy': middle, 'r': _SPOT_R}),
                   GeometrySpec('right', 'rectangle', {'x0': middle + 0.2 * _SPOT_R, 'y0': 0.0, 'x1': 2.0 * middle,
                                                       'y1': 2.0 * middle})],
        _SPOT_R / 10.0, 'disk', size=(2.0 * middle, 2.0 * middle), settings={'superfluid_fraction': 1.0})


def _dent_shift(place, weight) -> float:
    """[Hz] for w(r / R) [rad/s per m of the whole film], the vortex at `place` [m] from the middle."""
    nodes, weights = np.polynomial.legendre.leggauss(120)
    area, turns = math.pi * _DISK_R ** 2, CIRCULATION_QUANTUM / (2.0 * math.pi * (_DISK_R ** 2 - place ** 2))
    even = float((weights * (0.5 * (nodes + 1.0)) * weight(0.5 * (nodes + 1.0))).sum())
    angles, image, total = 2.0 * math.pi * (np.arange(240) + 0.5) / 240, _DISK_R ** 2 / place, 0.0
    for angle in angles:                                                    # rays from the vortex, even in ln(distance)
        reach = math.sqrt(_DISK_R ** 2 - (place * math.sin(angle)) ** 2) - place * math.cos(angle)
        width = 0.5 * math.log(reach / _CORE)
        away = _CORE * np.exp(width * (nodes + 1.0))
        x, y = place + away * math.cos(angle), away * math.sin(angle)
        apart = (x - image) ** 2 + y ** 2
        flow = CIRCULATION_QUANTUM / (2.0 * math.pi) * np.stack([
            y / apart - y / away ** 2, (x - place) / away ** 2 - (x - image) / apart])
        answer = (weight(np.hypot(x, y) / _DISK_R) - even) / (area * _RHO * 3.0 * _ALPHA / _THICKNESS ** 4)
        pressure = _RHO * (0.5 * _FRACTION * (flow ** 2).sum(axis=0) - turns * (x * flow[1] - y * flow[0]))
        total -= float((weights * width * away ** 2 * answer * pressure).sum())
    return total / len(angles)


def _slope_error(film, middle, away=0.0, pair=0.0) -> float:
    """Relative error of the drift of a vortex at r = away R on a film thicker by e = 5 s + s x / R, against
    kappa / (4 pi) ln(a0 R / (R^2 - r^2)) z x grad e; the still film answers its flow with grad phi. (e and psi
    harmonic, psi = 0 at the edge: int e |grad psi|^2 dA is e at the vortex x int |grad psi|^2 dA; vortex_drift.py.)
    pair: a vortex of the other sense at the distance d = pair x R < 0.1 R, u the unit vector between them, both beside
    the middle: it adds -kappa / (4 pi) z x (ln(d / R) - u u .) grad e."""
    from scipy.sparse.linalg import spsolve
    from .vortex_drift import FilmNow, FlowDivergence, PlaceFit
    small, vortices, space = 1e-6, film.vortices, film.static_space
    unit, quanta = np.array([0.6, 0.8]), np.array([1, -1] if pair else [1])
    place = middle + _DISK_R * np.outer([0.5 * pair, -0.5 * pair] if pair else [away], unit)
    numbers = np.arange(1, len(quanta) + 1)
    flow, mobile = vortices.flow, vortices.mass_at_quadrature
    own = flow.solve(place, quanta)
    still = own.velocity(vortices._cores(own.elements, own.quanta))
    thicker = small * (5.0 + (space.dof_points[:, 0] - middle) / _DISK_R)
    more, phi = np.expm1(space.values_at_quadrature(np.log1p(thicker))), np.zeros(space.n_dofs)
    phi[1:] = spsolve(space.stiffness(mobile * (1.0 + more))[1:, 1:].tocsc(),
                      -space.gradient_load((mobile * more)[..., None] * still)[1:])
    now = FilmNow(flow, phi, np.log1p(thicker), PlaceFit(vortices.edges, film.element_sizes, space.held),
                  (place, quanta, numbers), FlowDivergence(space, mobile).slope(still), _CORE)
    found = now.at_vortices(place, quanta, numbers, own.elements, own.reference)[0][0]
    room = _DISK_R * (1.0 - away ** 2)
    along = np.array([math.log(_CORE / room), 0.0])                                                   # grad e: along x
    if pair:
        along -= math.log(pair) * np.array([1.0, 0.0]) - unit[0] * unit
    pull = CIRCULATION_QUANTUM / (4.0 * math.pi) * small / _DISK_R * np.array([-along[1], along[0]])
    return float(np.linalg.norm(found - pull) / np.linalg.norm(pull))


def _check_light(results_by_name):
    from .light_in_time import FlowShift
    from .vortex_motion import VortexArray
    checks, results = SubChecks(), results_by_name['warm']
    film = results.session.physics[_PHYSICS]
    records = {record['check']: record['residual'] for record in results.summary()['conservation']['checks']}
    checks.add('balances', {'film_energy_balance', 'film_heat_balance'} <= set(records), sorted(records))
    checks.add_bound('balanced', max(records.values()), 1e-8)
    path, light = results.result(_PHYSICS, 'path'), results.result(_PHYSICS, 'laser')['series']
    checks.add('starts_without_shift', light['vortex_shift'][0] == 0.0 and light['vortex_shift'][-1] != 0.0)
    # dE/dt = a kappa D c^2 with |x'|^2 = (1 + a^2) c^2, a at the temperature of the film
    times, loss = np.asarray(path['x']), film.vortices.history.booked('friction_loss')
    x, y = (np.asarray(path['series'][name]) for name in ('x_1', 'y_1'))
    warm = 0.8 + float(film.time_stepper.warmth(times[-1])[1].mean())
    drag, step = _GRIPS * (warm / 0.8) ** _POWER, times[-1] - times[-2]
    speed = math.hypot(x[-1] - x[-2], y[-1] - y[-2]) / step
    checks.add_bound('film_warmed', drag / _GRIPS, 1.5, at_least=True)
    checks.add_relative('friction_of_a_warm_film', (loss[-1] - loss[-2]) / step,
                        drag * CIRCULATION_QUANTUM * _MASS * speed ** 2 / (1.0 + drag ** 2), 1e-2)
    space, middle = film.static_space, 1.1 * _DISK_R
    checks.add_bound('pull_of_a_slope', _slope_error(film, middle), 5e-3)
    checks.add_bound('pull_beside_the_edge', _slope_error(film, middle, 0.98), 1.5e-2)
    checks.add_bound('pull_beside_a_vortex', _slope_error(film, middle, pair=0.03), 1.5e-2)

    def weight(radius):
        return 1e18 * np.exp(-((radius - 0.7) / 0.5) ** 2)
    shift = FlowShift(film, space.load(weight(np.linalg.norm(space.points - middle, axis=-1) / _DISK_R)) / space.area)
    for place in (0.3, 0.6):
        checks.add_relative(f'dent_at_{place:g}', shift(VortexArray([[middle, middle + place * _DISK_R]], [1], [])) / (
            2.0 * math.pi), _dent_shift(place * _DISK_R, weight), 5e-3)
    _check_spot(checks, *(results_by_name[name] for name in ('dent', 'turns')))
    return checks.result()


def _check_spot(checks, still, turning) -> None:
    from .vortex_light_path import light_pull
    film = still.session.physics[_PHYSICS]
    pull = light_pull(film, film.typed_lights['lamp'], film.optomechanical_couplings[0])
    checks.add_relative('shift_by_a_dent', float(pull @ (film.profile.thickness - film.vortices._rest_thickness)) / (
        2.0 * math.pi), _DENTED, 5e-3)
    checks.add_relative('shift_along_a_path', still.result(_PHYSICS, 'path')['series']['light_shift_g0'][0], _DENTED, 2e-3)
    path = turning.result(_PHYSICS, 'path')
    shift, area = path['series']['light_shift_g0'], path['areas'][0]
    checks.add_bound('even_on_a_circle', float(np.ptp(shift)) / _DENTED, 2e-3)
    out = math.acos(0.5) / (2.0 * math.pi) * _SPOT_TURN                           # it begins inside, at the angle 0
    checks.add_relative('time_inside', area['time_inside'], 5.0 * out, 1e-3)
    checks.add('crossings', (area['entries'], area['exits'], area['first_inside'], area['inside_at_the_end']) == (
        2, 3, 0.0, False), area)


# ---- superfluid_film_vortex_refusals ----
def _check_refusals(results_by_name):
    from ...model.validate import validate
    checks = SubChecks()

    def errors(*features):
        model = _spec('refusals', features, _still(), [_circle('disk', _RADIUS)], _RADIUS / 5.0, 'disk')
        return ' | '.join(issue.message for issue in validate(model) if issue.level == 'error')
    motion = {'duration': 1e-3}
    for name, text, features in (
            ('outside', 'outside the drawing', [_vortex('one', 3.0 * _RADIUS)]),
            ('no_quantum', 'which is no flow', [_vortex('one', 0.0, quanta=0)]),
            ('no_place', 'has no place', [FeatureSpec('one', 'vortex')]),
            ('nothing_moves', 'no vortex to move', [FeatureSpec('path', 'vortex_motion', [], motion)]),
            ('two_motions', 'has one vortex_motion', [_vortex('one', 0.0), FeatureSpec('a', 'vortex_motion', [], motion),
                                                      FeatureSpec('b', 'vortex_motion', [], motion)]),
            ('sign_unknown', 'a splitting is < 0', [FeatureSpec('a', 'vortex_count', [], {
                'measured_splittings': [[1, -20.0, 1.0]]})]),
            ('two_counts', 'has one vortex_count', [FeatureSpec(name, 'vortex_count') for name in 'ab'])):
        found = errors(*features)
        checks.add(name, text in found, found)
    path = FeatureSpec('path', 'vortex_motion', [], motion)
    found = errors(_vortex('one', 0.0), *_tables(), path)
    checks.add('accepted', not found, found)

    def hinted(film, *features, **settings):
        shapes = [_circle('disk', _RADIUS), _circle('inside', 0.2 * _RADIUS), GeometrySpec(
            'ring', 'difference', {'base': 'disk', 'subtract': ['inside']}), GeometrySpec(
            'oval', 'ellipse', {'cx': _MIDDLE, 'cy': _MIDDLE, 'a': _RADIUS, 'b': 0.9 * _RADIUS})]
        model = _spec('round film', [_vortex('one', 0.5 * _RADIUS), path, *features], _still(),
                      shapes[:3] if film == 'ring' else [shape for shape in shapes if shape.name == film],
                      _RADIUS / 5.0, film, settings=settings)
        return any(issue.level == 'info' and _OUTLINE in issue.message for issue in validate(model))
    told = [hinted('disk'), hinted('ring'), hinted('oval'), hinted('disk', FeatureSpec('site', 'pin_site', [], {
        'positions': [[_MIDDLE, _MIDDLE]], 'radius': 1e-7, 'depth': 1e-21})), hinted('disk', up_direction='x')]
    checks.add('round_film_told', told == [True, True, False, False, False], told)
    return checks.result()


VORTEX_CASES = (
    SelfTestCase(
        'superfluid_film_vortex_flow', 'Superfluid film: one vortex, current around a hole',
        'A vortex halfway out on a disk drifts and turns around the middle as its mirror image demands, with the known energy '
        'and angular momentum; energy of a vortex in the middle of a square (conformal radius); a current of three quanta '
        'around a hole: energy, angular momentum and speed. Rings of vortices on outline films that cover the axis '
        'below: angular momentum, no flow around the rim, one ring alone on a closed film is refused. The note on a film '
        'that goes on around the rim, gone with film_ends_at_edge.',
        _flow_specs, _check_flow),
    SelfTestCase(
        'superfluid_film_vortex_splitting', 'Superfluid film: splitting of waves by vortices',
        'Lowest waves (m = 1) of a disk with four quanta in the middle and four halfway out, on the plane (clockwise; the '
        'second on a pinning site) and as an outline (counter-clockwise): first-order parts against Bessel integrals, '
        'their sum against the solve with flow, their change along the path of the vortices and its map; three pairs '
        'of order 5 to 12 within 2 %, each against its own integral; two equal disks, a flow on one, whose waves at '
        'rest are on both; a film that warms its solid: the same splitting whichever wave the study solves; no '
        'splitting beyond that of the mesh without vortices; the flow on a disk whose thin edge carries no long waves; '
        'partners that an uneven film holds apart; crests around, and how the two tables name each other; '
        'progress of a solve and its stop. The number of vortices from splittings: mean and spread of the signal over '
        'a disk, eight quanta at two known places, the error it tells against random places.',
        _splitting_specs, _check_splitting),
    SelfTestCase(
        'superfluid_film_vortex_pair', 'Superfluid film: a pair of opposite vortices in motion',
        'Two vortices 4 um apart on a square: without friction they cross it with constant energy, with friction they '
        'approach as s^2 = s0^2 - 2 a kappa t / pi and vanish.',
        _pair_specs, _check_pair),
    SelfTestCase(
        'superfluid_film_vortex_paths', 'Superfluid film: paths of one vortex',
        'One vortex turns around the middle of a disk at the known rate inside a time_dependent run while the film stays at '
        'rest; on a film whose thickness varies by a quarter across the disk it leaves that circle and keeps its '
        'energy; with friction it reaches 0.8 of the radius after the time and the angle of the closed form.',
        _path_specs, _check_paths),
    SelfTestCase(
        'superfluid_film_vortex_in_light', 'Superfluid film: a vortex on a film in light',
        'Light warms a disk with a vortex in a time_dependent run: balances of energy and heat, friction that follows '
        'the temperature of the film by a friction_law; the pull of a sloping film at a vortex; the shift of a light resonance by the dent that a turning vortex '
        'carries along against the integral over its flow. At rest: the light shift by the whole dent of a vortex, solved and '
        'along a path, against a radial solution, and the time in a drawn area on a circle.',
        _light_specs, _check_light, backends=('cpu',)),
    SelfTestCase(
        'superfluid_film_vortex_refusals', 'Superfluid film: refused vortex features',
        'A place outside the drawing, no quantum, no place, motion without a vortex, two motions, two counts and a '
        'splitting < 0 typed as unsigned are refused; a complete set is accepted.',
        no_runs, _check_refusals),
)
