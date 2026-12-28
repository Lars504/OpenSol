"""Self-tests of the flow of moving vortices on films over bent faces (vortex_flow_charts): sphere, cylinder
between two edges with uneven film, disk on a post, ring with a hole, against closed forms."""
# a0 = core radius, D = rho_s d, kappa = h / m4, unit of energy kappa^2 D / (4 pi).
#   disk of any outline on a post: w = exp(u + i phi), u = - int ds / r from the place to the post, lays the film flat on |w| < 1:
#       E = ln((1 - |w|^2) r / (|w| a0)), speed (kappa / (4 pi)) |dE / ds| around the axis
#   cylinder of radius R, height H, D = D0 exp(2 b z): psi = sqrt(D) u, lap u = b^2 u, so that with x_i = (R phi, z),
#       z_i the height:
#       psi = -c sqrt(D) sum over images +- K0(b |x - x_m|), c = kappa sqrt(D_i) / (2 pi), images at z_i + 2 k H (+) and
#       -z_i + 2 k H (-), each every 2 pi R: psi = 0 on both edges, which gives them the circulations int d psi / d z / D ds
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from .selftests_vortices import CIRCULATION_QUANTUM
from .selftests_vortices_3d import _SECTION, _loops, _ring_mesh

_UM, _CORE, _MASS = 1e-6, 1e-10, 3.9e-6                                     # [m], [m], [kg/m^2]
_UNIT = CIRCULATION_QUANTUM ** 2 * _MASS / (4.0 * math.pi)                  # [J]
_DISK, _THICK, _POST, _RIM = 3.0 * _UM, 0.2 * _UM, 1.0 * _UM, 0.05 * _UM
_TURNS = 48                                                                 # elements around


def _turned(pieces, turns=_TURNS):
    """The film a line turned around z leaves; pieces: (function t -> (r, z), cells), the first may start on the axis.
    Every triangle hangs on a loose tetrahedron, as films are faces of solids."""
    from dataclasses import replace
    from ...fem.mesh3d import build_tetrahedron_mesh
    from .space_surface import surface_film_space
    from .surface_loops import SurfaceLoops
    knots = [np.array(piece(half / (2.0 * cells))) for piece, cells in pieces for half in range(2 * cells)]
    knots = np.array(knots + [pieces[-1][0](1.0)])

    def place(half, k):
        turn = math.pi * k / turns
        return np.array([knots[half][0] * math.cos(turn), knots[half][0] * math.sin(turn), knots[half][1]])
    points, rings, triangles, middles = [], [], [], {}
    for ring in range(0, len(knots), 2):
        count = turns if knots[ring][0] > 0.0 else 1
        rings.append([len(points) + k % count for k in range(turns)])
        points += [place(ring, 2 * k) for k in range(count)]
    for row, (above, below) in enumerate(zip(rings[:-1], rings[1:])):
        for k in range(turns):
            following, half = (k + 1) % turns, 2 * row
            for ends, middle in (((below[k], below[following]), (half + 2, 2 * k + 1)), ((above[k], below[k]), (half + 1, 2 * k)),
                                 ((above[k], above[following]), (half, 2 * k + 1)),
                                 ((above[k], below[following]), (half + 1, 2 * k + 1 + (above[0] == above[1])))):
                if ends[0] != ends[1] and tuple(sorted(ends)) not in middles:
                    middles[tuple(sorted(ends))] = place(*middle)
            triangles.append((above[k], below[k], below[following]))
            if above[0] != above[1]:
                triangles.append((above[k], below[following], above[following]))
    points, triangles = np.array(points), np.array(triangles)
    a, b, c = (points[triangles[:, corner]] for corner in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.sqrt(np.linalg.norm(normal, axis=1))[:, None]
    mesh = build_tetrahedron_mesh(np.concatenate([points, (a + b + c) / 3.0 - normal]),
                                  np.column_stack([triangles, len(points) + np.arange(len(triangles))]))
    bent = mesh.points[mesh.edges].mean(axis=1)
    for row, ends in enumerate(np.sort(mesh.edges, axis=1).tolist()):
        bent[row] = middles.get(tuple(ends), bent[row])
    faces = np.flatnonzero((mesh.faces < len(points)).all(axis=1))
    return SurfaceLoops(surface_film_space(replace(mesh, edge_midpoints=bent), faces, np.ones(mesh.n_elements, dtype=bool)),
                        'the film')


def _line(start, end):
    return lambda t: (start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t)


def _disk(rim):
    """Outline from the middle of the top to the post, its rims rounded with this radius (0: sharp)."""
    def arc(start):
        middle = _THICK - rim if start == 0.0 else rim
        return lambda t: (_DISK - rim + rim * math.sin(start + 0.5 * math.pi * t),
                          middle + rim * math.cos(start + 0.5 * math.pi * t))
    pieces = [(_line((0.0, _THICK), (_DISK - rim, _THICK)), 8), (_line((_DISK, _THICK - rim), (_DISK, rim)), 1),
              (_line((_DISK - rim, 0.0), (_POST, 0.0)), 6)]
    return pieces if not rim else [pieces[0], (arc(0.0), 2), pieces[1], (arc(0.5 * math.pi), 2), pieces[2]]


def _disk_energy(pieces) -> tuple:
    """((n, 2) r and z on the outline, way along it (n,), energy (n,) in _UNIT of a vortex there)."""
    outline = np.concatenate([np.array([piece(t) for t in np.linspace(0.0, 1.0, 8001)[1:]]) for piece, _ in pieces])
    steps, r = np.hypot(*np.diff(outline, axis=0).T), outline[:, 0]
    change = np.diff(r) / r[:-1]
    # int ds / r over a straight step
    flat = np.where(np.abs(change) > 1e-9, np.log1p(change) / np.where(np.abs(change) > 1e-9, change, 1.0), 1.0)
    u = np.concatenate([[0.0], np.cumsum(steps / r[:-1] * flat)])
    w, arc = np.exp(u - u[-1]), np.concatenate([[0.0], np.cumsum(steps)]) + r[0]
    with np.errstate(divide='ignore'):
        return outline, arc, np.log((1.0 - w ** 2) * r / (w * _CORE))


def _check_disk(checks, name, rim):
    from .vortex_flow_charts import ChartFlow
    pieces = _disk(rim)
    loops = _turned(pieces)
    flow = ChartFlow(loops, np.full(loops.space.n_dofs, _MASS), free_lines=[0])
    outline, arc, exact = _disk_energy(pieces)
    r = outline[:, 0]
    ends = [2.0 * _UM, _DISK - 0.01 * _UM, 0.5 * (_DISK + _POST), _POST + 0.01 * _UM]
    top = outline[:, 1] > 0.5 * _THICK
    rows = [int(np.argmin(np.abs(r - ends[0]) + ~top)), int(np.argmin(np.abs(r - ends[1]) + ~top)),
            int(np.argmin(np.abs(r - ends[2]) + top)), int(np.argmin(np.abs(r - ends[3]) + top))]
    energy, speed = [], []
    for row in rows:
        turn = 0.3
        place = flow.locate([[r[row] * math.cos(turn), r[row] * math.sin(turn), outline[row, 1]]])
        found = flow.solve(place, [1], [0.0])
        energy.append(abs(found.energy(_CORE) / _UNIT - exact[row]))
        rate = CIRCULATION_QUANTUM / (4.0 * math.pi) * (exact[row + 1] - exact[row - 1]) / (arc[row + 1] - arc[row - 1])
        around = np.array([-math.sin(turn), math.cos(turn), 0.0])
        speed.append(np.linalg.norm(found.vortex_velocities(_CORE)[0] + rate * around) / max(abs(rate), 1e-3))
    checks.add_error(f'{name}_energy', max(energy), 3e-4)                   # of the logarithm
    checks.add_error(f'{name}_speed', max(speed), 4e-3)
    return loops


def _check_rim(checks, loops):
    """Two vortices on a film that thins towards the sharp rims of a disk, one in the last elements before a rim: its speed is
    the slope of the energy, which has no closed form here."""
    from .vortex_flow_charts import ChartFlow
    points, step, energy = loops.space.dof_points, 2e-4 * _UM, []
    away = _DISK - np.hypot(points[:, 0], points[:, 1]) + np.abs(np.abs(points[:, 2] - 0.5 * _THICK) - 0.5 * _THICK)
    flow = ChartFlow(loops, _MASS * (1.0 - 0.3 * np.exp(-away / (0.3 * _UM))), free_lines=[0])
    for reach in (-1.0, 1.0, 0.0):
        radius = _DISK - 0.06 * _UM + reach * step
        places = flow.locate([[radius * math.cos(0.3), radius * math.sin(0.3), _THICK], [0.0, 1.8 * _UM, _THICK]])
        found = flow.solve(places, [1, 1], [0.0])
        energy.append(found.energy(_CORE))
    drift = found.vortex_velocities(_CORE)[0] @ np.array([math.sin(0.3), -math.cos(0.3), 0.0])
    force = CIRCULATION_QUANTUM * found.roots[0] ** 2 * drift
    checks.add_relative('rim_speed', force, (energy[1] - energy[0]) / (2.0 * step), 2e-3)


def _cylinder_flow(place, source, bend, height):
    """(stream function / root of D there and its slopes, both for D0 = 1, c = 1) at (x, z) of a vortex at (x, z), its
    own -ln r left out where the two coincide."""
    from scipy.special import k0, k1
    value, slope = 0.0, np.zeros(2)
    for level in range(-8, 9):
        for turn in range(-8, 9):
            for sign in (1.0, -1.0):
                away = np.array([place[0] - source[0] - 2.0 * math.pi * _UM * turn,
                                 place[1] - sign * source[1] - 2.0 * level * height])
                size = math.hypot(*away)
                if size == 0.0:
                    value += math.log(0.5 * bend) + np.euler_gamma                  # K0(x) = -ln(x / 2) - gamma + ..
                    continue
                value -= sign * k0(bend * size)
                slope += sign * bend * k1(bend * size) * away / size
    return value, slope


def _check_cylinder(checks):
    from .vortex_flow_charts import ChartFlow
    height, bend, high = 2.0 * _UM, 0.4 / _UM, 0.6 * _UM
    loops = _turned([(_line((_UM, height), (_UM, 0.0)), 12)], 36)
    mass = _MASS * np.exp(2.0 * bend * loops.space.dof_points[:, 2])
    upper = int(np.argmax([line['centre'][2] for line in loops.lines]))
    flow = ChartFlow(loops, mass, free_lines=[upper])
    spot = 0.1 * _UM, high
    root = math.sqrt(_MASS) * math.exp(bend * high)
    strength = CIRCULATION_QUANTUM * root / (2.0 * math.pi)
    # circulation of the lower edge from the slope of psi across it
    across = [math.pi * _UM * (2.0 * k + 1.0) / 80 for k in range(80)]
    lower = strength / math.sqrt(_MASS) * 2.0 * math.pi * _UM * np.mean([_cylinder_flow((x, 0.0), spot, bend, height)[1][1]
                                                                           for x in across])
    circulations = np.zeros(2)
    circulations[1 - upper] = -lower
    turn = spot[0] / _UM
    place = flow.locate([[_UM * math.cos(turn), _UM * math.sin(turn), high]])
    found = flow.solve(place, [1], circulations)
    value, slope = _cylinder_flow(spot, spot, bend, height)
    value += math.log(_CORE)
    checks.add_error('cylinder_energy', abs(found.energy(_CORE) / _UNIT + value * (root ** 2 / _MASS)), 2e-3)
    # n x grad psi / D, n outwards: (x, z) -> (-z, x)
    drift = strength / root * (slope + value * np.array([0.0, bend]))
    exact = -drift[1] * np.array([-math.sin(turn), math.cos(turn), 0.0]) + np.array([0.0, 0.0, drift[0]])
    checks.add_error('cylinder_speed', np.linalg.norm(found.vortex_velocities(_CORE)[0] - exact) / np.linalg.norm(exact), 5e-3)


def _check_sphere(checks):
    from ...fem.curved3d import curved_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    from .vortex_flow_charts import ChartFlow
    loops, angle = _loops(curved_mesh(ball_mesh(6, _UM), [sphere_surface(_UM)])), 1.0
    flow = ChartFlow(loops, np.full(loops.space.n_dofs, _MASS))
    axis = np.array([2.0, -3.0, 6.0]) / 7.0
    aside = np.cross(axis, [0.0, 0.0, 1.0])
    places = flow.locate(_UM * np.stack([axis, math.cos(angle) * axis + math.sin(angle) * aside / np.linalg.norm(aside)]))
    pair = flow.solve(places, [1, -1])
    checks.add_error('sphere_energy', abs(pair.energy(_CORE) / _UNIT - 2.0 * math.log(
        2.0 * _UM * math.sin(0.5 * angle) / _CORE)), 1e-3)
    speed = CIRCULATION_QUANTUM / (4.0 * math.pi * _UM * math.tan(0.5 * angle))
    checks.add_error('sphere_speed', np.abs(np.linalg.norm(pair.vortex_velocities(_CORE), axis=1) / speed - 1.0).max(), 1e-2)
    checks.add_raises('sphere_sum', lambda: flow.solve(places, [1, 1]))
    checks.add_raises('long_step', lambda: flow.step(places, np.full(2, _UM + 0j)))
    coarse = _loops(curved_mesh(ball_mesh(2, _UM), [sphere_surface(_UM)]))
    checks.add_raises('coarse', lambda: ChartFlow(coarse, np.full(coarse.space.n_dofs, _MASS)).locate([[0.0, 0.0, _UM]]))
    return loops


def _check_ring(checks):
    from .vortex_flow_charts import ChartFlow
    loops, (a, b, height), steps = _loops(_ring_mesh()), _SECTION, 60
    middle = next(cut for cut in loops.sections([0.0, 0.0, 0.4 * height]) if cut['axis'] == 2)
    arm = next(cut for cut in loops.sections([0.5 * (a + b), 0.02 * a, 0.4 * height]) if cut['axis'] == 1)
    flow = ChartFlow(loops, np.full(loops.space.n_dofs, _MASS), loops.handle_loops(0, [middle['loop'], arm['loop']])[0])
    around, none = 2.0 * math.log(b / a) + height / a + height / b, flow.locate(np.zeros((0, 3)))
    for name, quanta, exact in (('hole', [1, 0], around), ('arm', [0, 1], 4.0 * math.pi ** 2 / around)):
        checks.add_relative(f'ring_{name}_energy', flow.solve(none, [], [], quanta).energy(_CORE) / _UNIT, exact, 1e-4)
    # no quanta: a place that only reads the flow
    probe = flow.locate([[b, 0.0, 0.5 * height]])
    speed = np.linalg.norm(flow.solve(probe, [0], [], [1, 0]).vortex_velocities(_CORE)[0])
    checks.add_relative('ring_hole_speed', speed, CIRCULATION_QUANTUM / (2.0 * math.pi * b), 1e-3)
    # one of a pair goes once around the ring on its top: a quantum passes, and the energy follows from the speeds met on the way
    radius, quanta, n = 0.5 * (a + b), np.zeros(2), np.array([1, -1])
    places = flow.locate([[radius, 0.0, height], [0.0, b, 0.5 * height]])
    energies, work, forces = [], 0.0, []
    for number in range(steps + 1):
        found = flow.solve(places, n, [], quanta)
        energies.append(found.energy(_CORE))
        turn = 2.0 * math.pi * number / steps
        outwards = np.array([math.cos(turn), math.sin(turn), 0.0])
        forces.append(CIRCULATION_QUANTUM * _MASS * found.vortex_velocities(_CORE)[0] @ outwards)          # [N], along the ring
        if number < steps:
            chart, target = flow.charts[places.chart[0]], turn + 2.0 * math.pi / steps
            element, shares = loops.locate([radius * math.cos(target), radius * math.sin(target), height])[1:3]
            step = np.array([chart.read_map(element, shares)[0][0] - places.w[0], 0.0])
            places, crossed = flow.step(places, step)
            quanta, places = quanta + crossed @ n, flow.settle(places)
    forces = np.array(forces)
    work = 2.0 * math.pi * radius / steps * (0.5 * (forces[1:] + forces[:-1])).sum()
    checks.add_error('ring_passed', float(np.abs(np.abs(quanta) - [0.0, 1.0]).max()), 1e-12, quanta=quanta.tolist())
    checks.add_relative('ring_work', abs(work), abs(energies[-1] - energies[0]), 1e-3)
    return loops


def _check_flow(results_by_name):
    from .film_charts import ElementSpace, FilmFaces
    checks = SubChecks()
    films = [('disk', _check_disk(checks, 'disk', _RIM), 1), ('sharp_disk', _check_disk(checks, 'sharp_disk', 0.0), 1),
             ('sphere', _check_sphere(checks), 2), ('ring', _check_ring(checks), 0)]
    _check_cylinder(checks)
    _check_rim(checks, films[1][1])
    # the curvature of the bent triangles, their edges and corners adds up to 2 pi x the Euler number
    for name, loops, euler in films:
        faces = FilmFaces(loops)
        space = ElementSpace(faces, np.arange(loops.space.n_elements), 4)
        edges = sum(len(line['edges']) for line in loops.lines)              # as many corners lie on the edge lines
        total = space.bending().sum() + math.pi * (2 * len(space.corners) - edges) - faces.angles.sum()
        checks.add_error(f'{name}_curvature', abs(total / (2.0 * math.pi) - euler), 1e-6)
    return checks.result()


def _moved(flow, points, quanta, times, friction, **more):
    """(MovingVortices, SurfaceHistory) after the motion; an edge line has all the quanta."""
    from .vortex_motion_surface import MovingVortices, SurfaceHistory, SurfaceMotion
    lines = [sum(quanta)][:len(flow.loops.lines)]
    vortices, history = MovingVortices(flow, flow.locate(points), quanta, lines, [], _CORE), SurfaceHistory(len(quanta))
    motion = SurfaceMotion(flow, friction, 0.0, _CORE, 2.0 * _CORE, end=times[-1], **more)
    motion.start(vortices, 0.0)
    motion.record(history, vortices, 0.0)
    motion.advance(vortices, times, history)
    return vortices, history


def _check_motion(results_by_name):
    """A pair on a sphere and a vortex on a disk on a post with sharp rims, slowed by friction, against the times that their
    energies give; a site below and above its critical speed."""
    from ...fem.curved3d import curved_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    from .film_charts import FilmFaces, NoChart, Patch
    from .vortex_flow_charts import ChartFlow
    from .vortex_motion_surface import SurfaceSites
    from .vortex_pinning import FREE, Pinning
    checks, kappa = SubChecks(), CIRCULATION_QUANTUM
    ball = _loops(curved_mesh(ball_mesh(8, _UM), [sphere_surface(_UM)]))
    flow, half = ChartFlow(ball, np.full(ball.space.n_dofs, _MASS), free_lines=[-1]), 0.5
    pair = _UM * np.array([[0.0, 0.0, 1.0], [math.sin(2.0 * half), 0.0, math.cos(2.0 * half)]])
    meeting = -4.0 * math.pi * _UM ** 2 / (0.2 * kappa) * math.log(math.cos(half))
    vortices, history = _moved(flow, pair, [1, -1], np.linspace(0.0, 1.1 * meeting, 5), 0.2)
    balance = history.balance()
    checks.add('sphere_pair_met', [event['kind'] for event in vortices.events] == ['pair'], str(vortices.events))
    checks.add_relative('sphere_meeting', vortices.events[0]['time'], meeting, 1e-3)
    checks.add_error('sphere_balance', np.ptp(balance) / _UNIT, 3e-3)

    pieces, friction, start = _disk(0.0), 0.3, 1.5 * _UM
    loops = _turned(pieces)
    flow = ChartFlow(loops, np.full(loops.space.n_dofs, _MASS), free_lines=[0])
    outline, arc, energy = _disk_energy(pieces)
    first = int(np.argmin(np.abs(outline[:, 0] - start) + (outline[:, 1] < 0.5 * _THICK)))
    slope = np.abs(np.diff(energy) / np.diff(arc))[first:-1]
    arrival = float((np.diff(arc)[first:-1] / slope).sum()) * 4.0 * math.pi / (friction * kappa)
    place = [[start, 0.0, _THICK]]
    # two steps between records are long ones: over rims and from chart to chart
    vortices, history = _moved(flow, place, [1], np.linspace(0.0, 1.1 * arrival, 4), friction)
    checks.add('disk_left_at_the_post', [event['kind'] for event in vortices.events] == ['edge'], str(vortices.events))
    checks.add_relative('disk_arrival', vortices.events[0]['time'], arrival, 5e-3)
    checks.add_error('disk_balance', np.ptp(history.balance()) / _UNIT, 3e-3)

    speed = float(np.linalg.norm(flow.solve(flow.locate(place), [1], [0.0]).vortex_velocities(_CORE)[0]))
    # without friction it comes back to its circle: the mesh alone would move it by some nm per turn
    vortices, history = _moved(flow, place, [1], np.linspace(0.0, 6.0 * math.pi * start / speed, 3), 0.0)
    checks.add_error('orbit_stays', abs(float(np.hypot(*vortices.positions[0, :2])) - start), 0.5e-9,
                     mesh_work=float(history.booked('mesh_work')[-1] / _UNIT))
    size, deep = 50e-9, 1e-20
    fastest = SurfaceSites(place, [size], [deep]).critical_speed(np.array([0]), np.array([1]), np.array([_MASS]))
    for name, share in (('holds', 1.05), ('lets_go', 0.95)):
        site = SurfaceSites(place, [size], [deep * share * speed / float(np.ravel(fastest)[0])])
        vortices, _ = _moved(flow, place, [1], np.array([0.0, 40.0 * size / speed]), 3.0, pinning=Pinning(site))
        checks.add(f'site_{name}', bool((vortices.inside != FREE).any()) == (share > 1.0), str(vortices.events))

    # a patch that meets an edge line in one corner only does not know that the stream function is constant there
    faces = FilmFaces(loops)
    line = np.unique(loops.edges[loops.lines[0]['edges']])
    corner = int(np.flatnonzero(np.isin(faces.corners, line).sum(axis=1) == 1)[0])
    checks.add_raises('patch_at_a_corner', lambda: Patch(faces, np.array([corner])), NoChart)
    around = faces.off_lines(np.array([corner]), corner)
    checks.add('patch_made_larger', len(around) > 1 and not len(faces.line_corners(around)), len(around))
    narrow = _turned([(_line((_UM, 0.1 * _UM), (_UM, 0.0)), 1)], 36)
    checks.add_raises('one_element_wide', lambda: ChartFlow(narrow, np.full(narrow.space.n_dofs, _MASS), free_lines=[0]).locate(
        [[_UM, 0.0, 0.05 * _UM]]))
    return checks.result()


CHART_FLOW_CASES = (
    SelfTestCase(
        'superfluid_film_3d_moving_vortices', 'Superfluid film (3D): flow for vortices that move',
        'One vortex on a disk on a post with round and sharp rims (top, rim, underside, 10 nm from the post) and on an '
        'uneven film around a cylinder with two edges, a pair on a sphere: energy and speed against closed forms; '
        'beside a sharp rim where the film thins, speed against the slope of the energy. One of a pair goes once '
        'around a ring: a quantum passes, and the energy is the work of its speeds. Too coarse meshes and too long steps are refused.',
        no_runs, _check_flow),
    SelfTestCase(
        'superfluid_film_3d_vortex_motion', 'Superfluid film (3D): vortices that move',
        'With friction a pair on a sphere meets, and a vortex on a disk on a post drifts over both sharp rims to the post, '
        'at the times that follow from the energies; the energy balance of both. A pinning site holds a vortex 5 % below its '
        'critical speed and not 5 % above it. Charts that meet an edge line in one corner are refused.',
        no_runs, _check_motion),
)
