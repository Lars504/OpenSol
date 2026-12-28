"""Self-tests of a vibrating solid driven together with its superfluid film (driven_wall.py): a gyroscope on springs,
the force of the helium on a wall of any motion, a disk on a post with a vortex against its joint modes, a shaken
support, an uneven body in 3D, a disk under a film seen from above (face_motion.py) and its swing (swing.py)."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, RefinementSpec, StudySpec
from .selftests import _ALPHA, _FRACTION, _RHO, _SIGMA
from .selftests_vortices import CIRCULATION_QUANTUM
from .selftests_wall_flow import (_DISK, _HIGH, _POST, _RING, _SLOW, _TALL, _THICK, _TUNED_3D, _circulating,
                                  _disk_model, _solid_disk_model, _tilted, _totals)
from .selftests_wall_motion import _FILM, _SIDES, _SOLID, _WAVES, _film_on, _given_modes, _springs

_TENSOR, _SHAKEN, _PROBE = 'tensor', 'shaken', 'probe'


# ---- superfluid_driven_wall_rigid (no runs). The tilting ring of superfluid_wall_flow_rigid under a torque T:
# chi_+- = 1 / (I (w0^2 (1 + j eta) - w^2) +- w L_z) for the two senses of its motion (driven_wall.py).
#
# Force on the wall at every node (WallForce) against the rows of the linear system: for walls of any motion U_k, with
# uneven film, flow, friction and weight, sum F . U_k = (K - w^2 M) a - f.
def _ring_mesh():
    from ...fem.selftests_harmonic import _rectangle_mesh
    return _rectangle_mesh(np.linspace(*_RING, 9), np.linspace(0.0, _TALL, 3))


def _ring_space(mesh):
    from .space_curve import outline_film_space
    return outline_film_space(mesh, np.flatnonzero(mesh.edge_elements[:, 1] < 0), np.ones(mesh.n_elements, dtype=bool),
                              azimuthal_order=1)


def _check_gyroscope(checks):
    from .linear import DrivenFilm
    from .modes import solve_film_modes
    from .wall_motion import WallMotion
    mesh = _ring_mesh()
    space = _ring_space(mesh)
    lowest = solve_film_modes(_film_on(space, None), 0.0, 1).modes[0].omega.real
    mass, eta = 600.0 * _RHO * _FILM * space.area * _RING[1] ** 2, 0.2
    spring = mass * (_SLOW * lowest) ** 2

    def response(omega, quanta, eta):
        """Angle per torque about one axis: the matrices of a wave that travels hold twice the energy."""
        film = _film_on(space, None)
        motion = WallMotion(space, _given_modes(mesh, _tilted, 1))
        film.add_wall_motion(_springs(film, motion, [mass], [spring * (1.0 + 1j * eta)]))
        if quanta:
            film.add_background_flow(_circulating(space, quanta))
        return DrivenFilm(film).solve(omega, {'solid_rate': np.array([2.0])}).extra['solid'][0]
    omega = 0.9 * _SLOW * lowest
    inertia = (0.5 * spring - 1.0 / response(omega, 0.0, 0.0).real) / omega ** 2           # with the helium it carries
    momentum = _FRACTION * _RHO * _FILM * CIRCULATION_QUANTUM * space.area / (2.0 * math.pi)
    middle = math.sqrt(0.5 * spring / inertia)
    worst = 0.0
    for omega in (0.9 * middle, middle, 1.1 * middle):
        found = np.array([response(omega, quanta, eta) for quanta in (1.0, -1.0)])
        expected = 1.0 / (0.5 * spring * (1.0 + 1j * eta) - inertia * omega ** 2
                          + omega * momentum * np.array([1.0, -1.0]))
        worst = max(worst, float(np.abs(found / expected - 1.0).max()))
    checks.add_error('gyroscope', worst, 1e-6)
    checks.add_bound('gyroscope_beyond_roundoff', momentum / inertia / (eta * middle), 1e-2, at_least=True)


def _check_force(checks, name, space, velocity, uneven):
    from .driven_wall import WallForce
    from .laws import VanDerWaals
    from .linear import DrivenFilm, LinearFilm
    from .wall_motion import moving_wall
    thickness = _FILM * (1.0 + 0.2 * uneven)
    film = LinearFilm(space, thickness=thickness, density=_RHO, surface_tension=_SIGMA,
                      restoring=VanDerWaals(_ALPHA).restoring(thickness), superfluid_density=_FRACTION * _RHO)
    size = np.abs(space.dof_points).max()
    places = space.dof_points / size
    first, second = places[:, 0], places[:, -1]
    shapes = np.stack([np.stack([first ** 2, 1.0 + first * second, second], axis=1),
                       np.stack([first * second, -first, first ** 2 - second], axis=1),
                       np.stack([first + second ** 2, second ** 2, 0.4 * first], axis=1)], axis=2)
    if space.kind == 'outline' or np.ptp(space.dof_points[:, 1]) == 0.0:
        shapes = shapes * first[:, None, None]
    gravity = np.arange(1.0, 3.0 if space.kind == 'outline' else 4.0)[::-1] * 1e7
    mass, omega = _RHO * _FILM * space.area, 2.0 * math.pi * 3e7
    bending, inertia = 2.0 * mass * omega ** 2 * np.diag([1.0, 2.0, 3.0]), mass * np.eye(3)
    film.add_wall_motion(moving_wall(film, shapes, inertia, bending, gravity=gravity))
    film.add_flow_damping(0.3 * omega)
    mobile = 1.3 * film.superfluid_density
    film.add_background_flow(velocity, mobile)
    force = WallForce(film, velocity, mobile[..., None] * velocity)
    drive = mass * omega ** 2 * np.array([1.0, 0.5 + 1.0j, -2.0])
    state = DrivenFilm(film).solve(omega, {'solid_rate': drive})
    amplitude = state.extra['solid']
    expected = (bending - omega ** 2 * inertia) @ amplitude - drive
    found = np.einsum('nc,nck->k', force.loads(omega, [state], gravity)[0], shapes)
    checks.add_error(f'{name}_force', float(np.abs(found - expected).max() / np.abs(expected).max()), 1e-9)


def _check_driven_rigid(results_by_name):
    from ...fem.mesh3d import structured_box_mesh
    from .space import planar_film_space
    from .space_surface import surface_film_space
    checks = SubChecks()
    _check_gyroscope(checks)
    space = _ring_space(_ring_mesh())
    _check_force(checks, 'outline', space, _circulating(space, 40.0), space.points[..., 1] / _TALL)
    mesh = structured_box_mesh(*(np.linspace(-0.5 * side, 0.5 * side, 3) for side in _SIDES))
    space = surface_film_space(mesh, np.flatnonzero(mesh.face_elements[:, 1] < 0), np.ones(mesh.n_elements, dtype=bool))
    around = np.cross(space.normals, np.array([0.3, -0.5, 1.0]))
    _check_force(checks, 'surface', space, 3.0 * around, space.points[..., 0] / _SIDES[0])
    mesh = _ring_mesh()
    space = planar_film_space(mesh)
    around = np.stack([-space.points[..., 1], space.points[..., 0]], axis=-1) / _RING[1]
    _check_force(checks, 'plane', space, 3.0 * around, space.points[..., 1] / _TALL)
    return checks.result()


# ---- superfluid_driven_disk: the disk on a post of superfluid_vibrating_sphere_flow, vortex halfway. The resonances of
# chi_+ and chi_- = chi_xx -+ j chi_odd (a straight line through 1 / chi at two frequencies beside each) are the joint
# modes of the eigen study, f_0 +- splitting / 2. Its foot shaken by 1 m as a turning wave: the motion that a probe of
# the solid reads is chi_xx - j chi_odd of the tensor "shaken".
#
# superfluid_driven_uneven_disk: the same disk in 3D with a heavy piece on one side: chi_xy is not 0 without the
# vortex, chi_odd is; with it chi_odd as read at once (where the force acts) and from a second solve with the flow
# turned around (the same place named) agree.
_LOSS, _OFFSET = 1e-5, 2e-6
_JOINT = (980342.4, 982210.1, 1049520.9, 1051821.9)          # [Hz], by which the frequencies are chosen
_AWAY, _UNEVEN_AT = 0.95e6, 1.0e6


def _driven(spec, frequencies, *features):
    film = spec.physics[0]
    film.features = [feature for feature in film.features if feature.type != 'vortex_splitting'] + list(features)
    spec.materials[0].properties['mechanical_loss_factor'] = _LOSS
    spec.study = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': frequencies, 'snapshots': 'last'})
    return spec


def _shaken_disk():
    spec = _disk_model(0.5 * _DISK)
    spec.geometry.append(GeometrySpec('rim', 'point', {'x': _DISK, 'y': _HIGH + _THICK}))
    spec.physics[1].features = [FeatureSpec('foot', 'displacement', ['y_lo'], {'u_x': 1.0, 'u_y': 0.0, 'u_z': -1.0}),
                                FeatureSpec(_PROBE, 'frequency_probe', ['rim'])]
    frequencies = [_AWAY, *(value * (1.0 + side * _OFFSET) for value in _JOINT for side in (-1.0, 1.0))]
    return _driven(spec, frequencies, FeatureSpec(_TENSOR, 'response_tensor', ['disk']),
                   FeatureSpec(_SHAKEN, 'response_tensor', ['disk'], {'drive': 'shaking', 'read_at': 'rim'}))


def _uneven_disk(quanta):
    spec = _solid_disk_model(_TUNED_3D, 1.016e6, 4)
    film, middle = spec.physics[0], 0.5 * spec.domain.size_x
    spec.geometry.append(GeometrySpec('lump', 'cylinder_z', {'cx': middle + 0.8e-6, 'cy': middle + 0.5e-6, 'r': 0.4e-6,
                                                             'z0': _HIGH, 'z1': _HIGH + _THICK}))
    spec.materials.append(MaterialSpec('heavy', library='silica', properties={'rho': 2600.0}, selection=['lump']))
    for owner in (spec.materials[0], film.features[0]):
        owner.selection.append('lump')
    film.features = [feature for feature in film.features if feature.type != 'vortex' or quanta]
    return _driven(spec, [_UNEVEN_AT], FeatureSpec(_TENSOR, 'response_tensor', ['disk']),
                   FeatureSpec('again', 'response_tensor', ['disk'], {'read_at': 'disk'}))


def _driven_specs():
    return {'modes': _disk_model(0.5 * _DISK), 'shaken': _shaken_disk()}


def _uneven_specs():
    return {'still': _uneven_disk(0), 'turning': _uneven_disk(1)}


def _entries(results, physics, feature) -> dict:
    """{name: complex values} of a table with the series <name>_re, _im."""
    series = results.result(physics, feature)['series']
    return {name[:-3]: np.asarray(series[name]) + 1j * np.asarray(series[name[:-3] + '_im'])
            for name in series if name.endswith('_re')}


def _check_driven_disk(results_by_name):
    checks = SubChecks()
    rows, driven = _totals(results_by_name['modes']), results_by_name['shaken']
    chi = _entries(driven, _WAVES, _TENSOR)
    poles = {}
    for sense in (1.0, -1.0):
        line = 1.0 / (chi['chi_xx'] - 1j * sense * chi['chi_odd'])[1:].reshape(4, 2)
        frequencies = np.array(_JOINT)[:, None] * (1.0 + _OFFSET * np.array([-1.0, 1.0]))
        found = frequencies[:, 0] - line[:, 0] * np.diff(frequencies)[:, 0] / np.diff(line)[:, 0]
        poles[sense] = found.real[np.abs(found / np.array(_JOINT) - 1.0) < 1e-4]
    splitting, modes = poles[1.0] - poles[-1.0], results_by_name['modes'].session.physics[_WAVES].eigen_solve.modes
    expected = np.sort([mode.omega.real for mode in modes]) / (2.0 * math.pi)
    checks.add_error('frequency', float(np.abs(poles[1.0] / expected - 1.0).max()), 2e-7, found=poles[1.0].tolist(),
                     expected=expected.tolist())
    checks.add_error('splitting', float(np.abs(splitting / rows['solved_splitting'] - 1.0).max()), 1e-4,
                     found=splitting.tolist(), expected=list(rows['solved_splitting']))
    shaken, probe = _entries(driven, _WAVES, _SHAKEN), _entries(driven, _SOLID, _PROBE)['u_x']
    turning = shaken['chi_xx'] - 1j * shaken['chi_odd']
    checks.add_error('probe', float(np.abs(probe / turning - 1.0).max()), 1e-5)
    return checks.result()


# superfluid_face_disk: the same disk with film on its upper face only. Seen from above (film and vortex in the plane,
# the solid as a section beside it) and as an outline (vortices spread over the ring through that vortex, the same in
# first order) the joint modes and their splittings agree; the detuning of the two meshes leaves some Hz. Foot shaken
# along x: the probe in the section reads the motion along x of the tensor.
_MIDDLE = 2.4 * _DISK


def _from_above():
    spec = _disk_model(0.5 * _DISK)
    film, place = spec.physics[0], [_MIDDLE, 1.5 * _DISK]
    spec.domain.size_x = 3.6 * _DISK
    spec.geometry.append(GeometrySpec('view', 'circle', {'cx': place[0], 'cy': place[1], 'r': _DISK}))
    film.type, film.features[0] = 'superfluid_film', FeatureSpec('coating', 'film', ['view'])
    film.features[1] = FeatureSpec('turning', 'vortex', [], {'positions': [[place[0], place[1] - 0.5 * _DISK]]})
    for name in ('azimuthal_order', 'wall_curvature'):
        film.settings.pop(name)
    spec.meshes = [MeshSpec(name='elements', kind=TRIANGLE_MESH, mode='nonuniform', dx=_DISK / 6.0, refinements=[
        RefinementSpec(name, 0.5 * _POST) for name in ('disk', 'post')])]
    spec.study.settings['n_resonances'] = 4
    return spec


def _face_specs():
    outline, above, shaken = _disk_model(0.5 * _DISK), _from_above(), _from_above()
    outline.physics[0].features[0].params.update(coat_side=False, coat_underside=False)
    shaken.geometry.append(GeometrySpec('rim', 'point', {'x': _DISK, 'y': _HIGH + _THICK}))
    shaken.physics[1].features = [FeatureSpec('foot', 'displacement', ['y_lo'], {'u_x': 1.0, 'u_y': 0.0, 'u_z': -1.0}),
                                  FeatureSpec(_PROBE, 'frequency_probe', ['rim'])]
    return {'outline': outline, 'above': above,
            'shaken': _driven(shaken, [_AWAY], FeatureSpec(_SHAKEN, 'response_tensor', ['disk'],
                                                           {'drive': 'shaking', 'read_at': 'rim'}))}


def _check_face_disk(results_by_name):
    checks = SubChecks()
    outline, above = (_totals(results_by_name[name]) for name in ('outline', 'above'))
    for column, tolerance in (('frequency_at_rest', 2e-4), ('solved_splitting', 1e-2), ('solid_share', 1e-2)):
        found, expected = np.array(above[column]), np.array(outline[column])
        checks.add_error(column, float(np.abs(found / expected - 1.0).max()), tolerance, found=found.tolist(),
                         expected=expected.tolist())
    shaken = _entries(results_by_name['shaken'], _WAVES, _SHAKEN)['chi_xx']
    probe = _entries(results_by_name['shaken'], _SOLID, _PROBE)['u_x']
    checks.add_error('probe', float(np.abs(probe / shaken - 1.0).max()), 1e-5)
    return checks.result()


def _check_uneven_disk(results_by_name):
    checks = SubChecks()
    still, flowing = (_entries(results_by_name[name], _WAVES, _TENSOR) for name in ('still', 'turning'))
    size = abs(still['chi_xx'][0])
    checks.add_bound('uneven_across', abs(still['chi_xy'][0]) / size, 1e-3, at_least=True)
    checks.add_error('uneven_odd', abs(still['chi_odd'][0]) / size, 1e-9)
    checks.add_bound('vortex_odd', abs(flowing['chi_odd'][0]) / size, 1e-2, at_least=True)
    again = _entries(results_by_name['turning'], _WAVES, 'again')
    checks.add_error('turned_around', float(np.abs(again['chi_odd'] / flowing['chi_odd'] - 1.0)[0]), 1e-8)
    return checks.result()


# ---- superfluid_swing. A rigid disk on a spring that holds it in the middle, spin L_z of the liquid, u = x + j y:
#   u'' = -w0^2 u - 2 g u' + j (L_z / I) u':  splitting L_z / (2 pi I), direction +pi x splitting x time,
# stepped by the implicit midpoint rule as a run in time, on uneven records. Envelope of the same disk of order m = 2;
# the counter-clockwise wave is (1, -j), with M_xy = +j pi x splitting the faster one.
def _check_turning_disk(checks):
    from .swing import PairSwing, SwingRecord, circular, decay_rate, slope, turned_angle
    frequency, splitting, damping, step, order = 1e6, 1500.0, 600.0, 5e-8, 2
    rates = np.array([[0.0, 1.0], [-(2.0 * math.pi * frequency) ** 2, -2.0 * damping + 2j * math.pi * splitting]])
    values, vectors = np.linalg.eig(rates)
    grown = (1.0 + 0.5 * step * values) / (1.0 - 0.5 * step * values)
    steps = np.delete(np.arange(8001), np.arange(5, 8000, 9))
    states = (vectors * np.linalg.solve(vectors, [1e-12 * np.exp(0.3j), 0.0])) @ grown[:, None] ** steps
    record = SwingRecord(step * steps, states[0].real, states[0].imag, states[1].real, states[1].imag, step)
    line = record.strongest()
    times, ccw, cw = record.lines(line, 2e-5)
    stretch = record.stretch(line)
    checks.add_error('read_frequency', abs(record.exact(line) / frequency - 1.0), 5e-4)
    read = slope(times, turned_angle(ccw, cw)) / math.pi * stretch
    checks.add_error('read_splitting', abs(read / splitting - 1.0), 1e-4)
    checks.add_error('read_decay', abs(decay_rate(times, ccw, cw) * stretch / damping - 1.0), 1e-4)
    middle, half = 2.0 * math.pi * frequency, math.pi * splitting
    pair = PairSwing(1, order, np.broadcast_to([[middle, 1j * half], [-1j * half, middle]], (2, 2, 2)), damping,
                     np.eye(2), np.ones(2))
    free, held = (pair.follow(np.array([0.0, end]), middle, *how) for end, how in (
        (1e-4, ((1.0, 0.0),)), (0.1, ((0.0, 0.0), (1.0, 0.0)))))
    checks.add_error('turned', abs(order * turned_angle(*circular(*free.T), order)[-1] / (half * 1e-4) - 1.0), 1e-9)
    tangent = math.tan(order * turned_angle(*circular(*held.T), order)[-1])
    checks.add_error('driven', abs(tangent * damping / half - 1.0), 1e-9)


def _swing_specs():
    spec = _from_above()
    spec.physics[0].features += [FeatureSpec('swing', 'swing', [], {'duration': 1e-4}),
                                 FeatureSpec('read', 'swing_table')]
    return {'turning': spec}


def _check_swing(results_by_name):
    checks = SubChecks()
    _check_turning_disk(checks)
    totals = _totals(results_by_name['turning'])
    table = results_by_name['turning'].result(_WAVES, 'read')
    found = {name: list(column) for name, column in zip(table['columns'], zip(*table['rows']))}
    checks.add('rows', found['resonance_at_rest'] == totals['resonance_at_rest'], str(found['resonance_at_rest']))
    for column in ('splitting_expected', 'splitting'):
        wrong = np.array(found[column]) / np.array(totals['solved_splitting']) - 1.0
        checks.add_error(column, float(np.abs(wrong).max()), 3e-3, found=found[column],
                         expected=totals['solved_splitting'])
    return checks.result()


SUPERFLUID_DRIVEN_WALL_CASES = (
    SelfTestCase(
        'superfluid_driven_wall_rigid', 'Driven body with a flow around it: gyroscope, force of the helium',
        'A coated ring on springs that tilts under a torque, with a current around it: angle per torque of both senses '
        'against 1 / (I (w0^2 (1 + j eta) - w^2) +- w L_z) (1e-6). The force of a film with flow, friction and weight '
        'on the nodes of a wall of any motion against the linear system of the film, on an outline, in 3D and on a '
        'plane (1e-9).',
        no_runs, _check_driven_rigid),
    SelfTestCase(
        'superfluid_driven_disk', 'Driven disk with a vortex: joint modes, shaken foot',
        'A disk on a post with a vortex halfway out: the resonances of its response tensor for both senses are the '
        'joint modes of the eigenfrequency study (2e-7) and lie as far apart as vortex_splitting says (1e-4). Its foot '
        'shaken: a probe of the solid reads the tensor (1e-5).',
        _driven_specs, _check_driven_disk),
    SelfTestCase(
        'superfluid_face_disk', 'Disk with a vortex: its film seen from above, the solid as a section',
        'The disk on a post with film on its upper face alone, as superfluid_film beside the section of the solid and '
        'as superfluid_film_axisymmetric: joint frequencies (2e-4), splittings by the vortex (1e-2) and energy in the '
        'solid (1e-2). Its foot shaken: a probe of the solid reads the tensor (1e-5).',
        _face_specs, _check_face_disk),
    SelfTestCase(
        'superfluid_driven_uneven_disk', 'Driven uneven disk in 3D: motion across the force with and without a vortex',
        'The disk of superfluid_driven_disk in 3D with a heavy piece on one side: chi_xy is not 0 without the vortex, '
        'chi_odd is (1e-9); with it chi_odd is the same from one flow and from the flow turned around (1e-8).',
        _uneven_specs, _check_uneven_disk, heavy=True),
    SelfTestCase(
        'superfluid_swing', 'Swing of a disk: vortices turn its direction',
        'A rigid disk on a spring with a spinning liquid: splitting and decay read from a made run in time (1e-4), the '
        'slow envelope and the angle under a steady force against closed forms (1e-9). The disk of '
        'superfluid_face_disk: the first-order splitting of its joint modes for a vortex at any place, and the turning '
        'of its swing, against the solve with that vortex (3e-3).',
        _swing_specs, _check_swing),
)
