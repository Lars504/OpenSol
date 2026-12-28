"""Self-tests of a vibrating solid under a flat film in time (wall_in_time.py): bodies that turn about their axis
against angular momentum, a film that stays while its floor turns, the push of light, a loss factor; a disk on a post
with a vortex against its joint modes, at rest beside a moving vortex, and its energy with high waves."""
import math

import numpy as np

from ...core.constants import HBAR
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import FeatureSpec, StudySpec
from .selftests_driven_wall import _from_above
from .selftests_vortices import _MIDDLE, _PHYSICS, _PLACE, _RADIUS, _RHO, _THICKNESS, _circle, _spec, _vortex
from .selftests_wall_flow import _SOLID, _WAVES

_HELIUM = 0.5 * math.pi * _RHO * _THICKNESS * _RADIUS ** 4                    # moment of inertia of the film [kg m^2]


def _session(spec):
    from ...model.builder import build
    return build(spec, log=lambda level, message: None)


def _in_time(steps, step) -> StudySpec:
    return StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': steps * step, 'n_snapshots': 1})


# ---- superfluid_wall_in_time_rigid (no runs): the coated disk of the vortex tests, free to turn about its axis with
# the angle a z x r, moment of inertia I of its own and I_n = (1 - rho_s / rho) I_helium that it drags along.
def _turning(points, inertia):
    """(n, 3, 1) displacement for a unit modal amplitude."""
    around = np.stack([-points[:, 1], points[:, 0], np.zeros(len(points))], axis=1)
    return around[..., None] / math.sqrt(inertia)


class _TurningDisk:
    """A run of `steps` steps of a film on it: angles, rates [rad/s] after every step. spring: bare frequency [Hz]."""

    def __init__(self, features, steps, step, inertia, spring=1.0, shift=None, rate=0.0, width=_RADIUS / 8.0,
                 **settings):
        from .wall_in_time import TypedSolid, WallInTime
        from .wall_motion import SolidModes
        self.session = _session(_spec('a disk that turns', features, _in_time(steps, step), [_circle('disk', _RADIUS)],
                                      width, 'disk', settings={'time_step': step, **settings}))
        self.film = film = self.session.runner.physics[_PHYSICS]
        self.stepper, shapes = film.time_stepper, _turning(film.static_space.dof_points - _MIDDLE, inertia)
        body = TypedSolid(SolidModes(
            'body', np.ones(1, dtype=int), np.array([(2.0 * math.pi * spring) ** 2]),
            np.linalg.norm(shapes, axis=1).max(axis=0), np.eye(1), film.static_space.dof_entities, shapes, 2))
        film.solid_name = 'body'
        self.stepper._system = self.stepper._now = None        # built already for the step of the study
        self.stepper.set_solid(lambda stepper: WallInTime(stepper, body, shift=shift))
        self.unit, self.step, self.steps = math.sqrt(inertia), step, steps                # modal amplitude per angle
        self.stepper.start(0.0)
        self.stepper.wall.add([0.0], [rate * self.unit])
        self.inertia = float(self.stepper.wall.mass[0, 0]) * self.unit ** 2

    def run(self, look):
        """look() after every step, as an array."""
        found = []
        for number in range(self.steps):
            self.stepper.step(self.film, number * self.step, self.step)
            found.append(look())
        self.session.close()
        return np.array(found)

    @property
    def motion(self) -> tuple:
        wall = self.stepper.wall
        return wall.amplitude[0] / self.unit, wall.rate[0] / self.unit


def _check_momentum(checks):
    """I dtheta/dt + L_z stays while friction moves a vortex outwards, and while a turning edge releases one."""
    from .laws import CIRCULATION_QUANTUM
    path = FeatureSpec('path', 'vortex_motion', [], {'friction': 0.5})
    disk = _TurningDisk([_vortex('one', _PLACE), path], 20, 3e-4, 0.01 * _HELIUM)
    history = disk.film.vortices.history
    mass, turns = float(disk.film.vortices.flow.mass_thickness[0]), 0.5 * CIRCULATION_QUANTUM

    def momentum(places):
        return turns * mass * (_RADIUS ** 2 - ((np.asarray(places) - _MIDDLE) ** 2).sum(axis=-1))
    start = float(momentum(disk.film.vortices.present.positions[0]))
    found = disk.run(lambda: (disk.motion[1], momentum(history.positions[-1][0]),
                              history.energies[-1] + history.booked('friction_loss')[-1],
                              disk.stepper.energy['total']))
    turned = disk.inertia * found[1:, 0]                       # each step sees the vortices of the step before
    checks.add_error('momentum', float(np.abs((turned + found[:-1, 1]) / start - 1.0).max()), 1e-5)
    checks.add_bound('momentum_moved', turned[-1] / start, 0.05, at_least=True)
    energy = found[:-1, 2] + found[1:, 3]
    checks.add_error('energy_of_vortex_and_disk', float(np.ptp(energy) / found[-1, 3]), 0.1)

    edge = 0.02                                                                                              # [m/s]
    path = FeatureSpec('path', 'vortex_motion', [], {'friction': 0.5, 'release_velocity': 0.5 * edge,
                                                     'edge_nucleation': True})
    disk = _TurningDisk([path], 6, 5e-5, 0.01 * _HELIUM, rate=edge / _RADIUS)
    history, start = disk.film.vortices.history, disk.inertia * edge / _RADIUS
    found = disk.run(lambda: (disk.motion[1], history.momenta[-1]))
    checks.add('released', [event['kind'] for event in history.events] == ['nucleation'], history.events)
    checks.add_error('momentum_of_a_release', float(np.abs(
        (disk.inertia * found[1:, 0] + found[:-1, 1]) / start - 1.0).max()), 1e-2)
    checks.add_bound('release_moved', found[-1, 1] / start, 0.02, at_least=True)


def _check_floor(checks):
    """A wave 0.1 d high of a film that is all superfluid stays in space while its floor turns by 45 degrees: moments of
    the thickness in the frame of the floor turn back."""
    steps, step, rate = 40, 3.2e-7, 0.25 * math.pi / (40 * 3.2e-7)
    wave = FeatureSpec('wave', 'initial_thickness', [], {'thickness_change': (
        f'{0.1 * _THICKNESS / _RADIUS!r} * (x - {_MIDDLE!r} + 0.5 * (y - {_MIDDLE!r}) ** 2 / {_RADIUS!r})')})
    moments, angles = [], None
    for own in (0.0, rate):
        disk = _TurningDisk([wave], steps, step, 100.0 * _HELIUM, rate=own, width=_RADIUS / 5.0,
                            superfluid_fraction=1.0)
        first, second = (disk.film.static_space.dof_points - _MIDDLE).T
        place = (first + 1j * second) / _RADIUS

        def look(disk=disk, place=place):
            weights = disk.stepper.thickness_change * disk.stepper.areas
            return disk.motion[0], weights @ place, weights @ place ** 2
        found = disk.run(look)
        angles = found[:, 0].real
        moments.append(found[:, 1:] * np.exp(1j * angles[:, None] * np.array([1.0, 2.0])))
    checks.add_relative('floor_turned', angles[-1], 0.25 * math.pi, 1e-3)
    still, moving = moments
    for index, tolerance in enumerate((5e-3, 2e-2)):
        checks.add_error(f'film_stays_{index + 1}', float(
            np.abs(moving - still)[:, index].max() / np.abs(still[:, index]).max()), tolerance)


def _check_light(checks):
    """Light of n photons switched on over a disk on a spring K turns it by x0 (1 - cos w t), x0 = -hbar n 2 pi G /
    K."""
    frequency, shift, photons, steps = 1e5, 1e15, 100.0, 40                                              # G [Hz/m]
    disk = _TurningDisk([
        FeatureSpec('lamp', 'typed_optical_resonance', [], {
            'optical_frequency': 1.934e14, 'shift_per_thickness': -1e10, 'linewidth': 1e8, 'light_profile': '1'}),
        FeatureSpec('g0', 'optomechanical_coupling', [], {'typed_resonance': f'{_PHYSICS}.lamp'}),
        FeatureSpec('cold', 'light_heating', [], {'absorption_rate': 0.0}),
        FeatureSpec('laser', 'light_drive', [], {'photon_number': photons, 'detuning': 0.0})],
        steps, 1.0 / (frequency * steps), _HELIUM, spring=frequency, shift=shift)
    stiffness = float(disk.stepper.wall.stiffness[0, 0]) * (disk.unit / _RADIUS) ** 2                      # at the rim
    moved = disk.run(lambda: disk.motion[0] * _RADIUS)
    omega = math.sqrt(stiffness * _RADIUS ** 2 / disk.inertia)
    turned = 2.0 * math.atan(0.5 * omega * disk.step)                                       # angle of the wave per step
    expected = -HBAR * photons * 2.0 * math.pi * shift / stiffness * (1.0 - np.cos(turned * np.arange(1, steps + 1)))
    checks.add_error('push_of_light', float(np.abs(moved - expected).max() / np.abs(expected).max()), 1e-6)


def _check_loss(checks):
    """A spring with the loss factor eta under a disk whose helium lowers its frequency W to w = 0.8 W: the swing falls
    at eta w / 2 x 2 x / (1 + x^2), x = w / W, from the first step on."""
    frequency, loss, steps, lost = 1e5, 2e-3, 100, []
    disk = _TurningDisk([], steps, 1.0 / (20.0 * frequency), 0.1 * _HELIUM / (0.8 ** -2 - 1.0),
                        spring=frequency * (1.0 + 0.5j * loss), rate=1.0)
    ratio, start = disk.unit / math.sqrt(disk.inertia), disk.stepper._energies()['total']
    disk.run(lambda: lost.append(disk.stepper.energy['total'] / start))
    omega = 2.0 * math.pi * frequency * ratio
    expected = loss * omega * 2.0 * ratio / (1.0 + ratio ** 2)                             # of the energy
    found = -np.polyfit(np.arange(steps), np.log(lost), 1)[0] / disk.step
    checks.add_relative('helium_carried', ratio, 0.8, 1e-3)
    checks.add_relative('loss_factor', found, expected / (1.0 + (0.5 * omega * disk.step) ** 2), 1e-2)


def _check_rigid(results_by_name):
    checks = SubChecks()
    _check_momentum(checks)
    _check_floor(checks)
    _check_light(checks)
    _check_loss(checks)
    return checks.result()


# ---- superfluid_face_disk_in_time: the disk of superfluid_face_disk with a vortex halfway out. A joint mode with
# that flow and a friction of the film, at a small height, runs as Re(c exp(j z t)), exp(j z a) = (2 + j w a) / (2 - j w
# a); its partner of the other sense would drift away by splitting x time. High waves, a moving vortex, losses and a
# shaken foot: change of energy = work - loss.
_TINY, _HIGH, _STEP, _DAMPING = 1e-14, 1e-9, 5e-8, 1e5


def _disk_in_time(steps, *features):
    spec = _from_above()
    film, solid = spec.physics
    film.features = [feature for feature in film.features if feature.type != 'vortex_splitting'] + [
        FeatureSpec('friction', 'linear_damping', [], {'rate': _DAMPING}), FeatureSpec('swing', 'solid_motion'),
                                                                                                    *features]
    film.settings['time_step'] = _STEP
    spec.study = _in_time(steps, _STEP)
    return spec


def _high_waves():
    spec = _disk_in_time(20, FeatureSpec('wave', 'initial_mode', [], {'amplitude': _HIGH}),
                         FeatureSpec('path', 'vortex_motion', [], {'friction': 0.1}))
    spec.materials[0].properties['mechanical_loss_factor'] = 1e-3
    pushed = f'1e-11 * sin({2.0 * math.pi * 1e6!r} * t)'
    spec.physics[1].features = [FeatureSpec('foot', 'displacement', ['y_lo'], {
        'u_x': pushed, 'u_y': 0.0, 'u_z': f'-({pushed})'})]
    return {'high': spec}


def _check_joint_mode(checks):
    from .modes import solve_film_modes
    session, steps = _session(_disk_in_time(60)), 60
    film, kept = session.runner.physics[_WAVES], []

    def state(solver, space):
        kept[:] = [min(solve_film_modes(solver.new_film(), solver.target_frequency, 4).modes,
                       key=lambda mode: mode.omega.real)]
        mode, moved = kept[0], _TINY * kept[0].extra['solid']
        return ((_TINY * mode.eta).real, (_TINY * mode.velocity_potential).real, moved.real,
                (1j * mode.omega * moved).real)
    stepper = film.time_stepper
    stepper._system = stepper._now = None
    stepper.add_initial('joint', state)
    for number in range(steps):
        stepper.step(film, number * _STEP, _STEP)
    found = stepper.wall.history.arrays()
    session.close()
    half = 0.5j * kept[0].omega * _STEP
    turned = ((1.0 + half) / (1.0 - half)) ** np.arange(steps + 1)
    first, second = (_TINY * kept[0].extra['solid']).reshape(2, -1) * stepper.wall.largest
    expected = np.stack([(turned[:, None] * part).real for part in (first, second)])
    miss = np.stack([found['a_x'], found['a_y']]) - expected
    checks.add_error('joint_mode', float(np.abs(miss).max() / np.abs(expected).max()), 1e-6)
    checks.add_bound('damped', abs(turned[-1]), 0.99)


def _check_still(checks):
    """A vortex on its way over many elements has no momentum in a direction: it leaves the solid at rest. Its flow at
    the quadrature points would swing it by 8e-14 m."""
    steps, step = 60, 2e-6
    spec = _disk_in_time(steps, FeatureSpec('path', 'vortex_motion', [], {'friction': 0.1}))
    spec.physics[0].settings['time_step'], spec.study = step, _in_time(steps, step)
    session = _session(spec)
    film = session.runner.physics[_WAVES]
    for number in range(steps):
        film.time_stepper.step(film, number * step, step)
    found, places = film.time_stepper.wall.history.arrays(), [row[0] for row in film.vortices.history.positions]
    crossed = len(np.unique(film.vortices.edges.locate(np.array(places))[0]))
    session.close()
    moved = np.abs([found['a_x'], found['a_y']]).max()
    checks.add_error('at_rest_beside_a_vortex', float(moved), 1e-15)
    checks.add_bound('elements_crossed', crossed, 10, at_least=True)


def _check_disk(results_by_name):
    checks, results = SubChecks(), results_by_name['high']
    _check_joint_mode(checks)
    _check_still(checks)
    records = {record['check']: record for record in results.summary()['conservation']['checks']}
    checks.add_error('energy_of_high_waves', records['film_energy_balance']['residual'], 1e-10)
    checks.add_error('volume', records['film_volume_balance']['residual'], 1e-10)
    swing = results.result(_WAVES, 'swing')
    shown = np.nanmax(np.asarray(results.field(f'{_SOLID}.u_abs').values))
    checks.add('recorded', len(swing['t']) == 21 and np.abs(swing['a_y']).max() > 0.0 and shown > 0.0, sorted(swing))
    return checks.result()


SUPERFLUID_WALL_IN_TIME_CASES = (
    SelfTestCase(
        'superfluid_wall_in_time_rigid', 'Turning disk under a film in time: angular momentum, light',
        'A coated disk free to turn about its axis: friction of a vortex on its way to the edge and one released at '
        'the turning edge hand their angular momentum and energy to it; a film without normal fluid stays in space '
        'with a wave of a tenth of its thickness while the disk turns by 45 degrees; the push of light on a disk on a '
        'spring; the loss factor of such a spring at the frequency with the helium.',
        no_runs, _check_rigid, backends=('cpu',)),
    SelfTestCase(
        'superfluid_face_disk_in_time', 'Disk with a vortex in time: joint mode, energy of high waves',
        'A disk on a post under a film seen from above: a joint mode with the flow of a vortex and friction runs as '
        'its frequency says (1e-6); a vortex that moves over many elements leaves the disk at rest; '
        'waves of a sixth of the thickness with a moving vortex, losses and a shaken foot keep the balance of energy.',
        _high_waves, _check_disk, backends=('cpu',)))
