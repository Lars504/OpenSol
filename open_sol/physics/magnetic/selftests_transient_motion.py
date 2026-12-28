"""Self-tests of the dynamic moving band and the time-domain core loss of magnetic_fields_transient: a magnet rotor
swinging in a uniform field (pendulum: the stiffness against the dipole torque, the period against 2 pi sqrt(J / k) and
the backward-Euler period), a magnet rotor locked to a rotating field under load (synchronous speed, load angle
sin(delta) = (T_L + b omega_s) / k, the averaged equation of motion), the energy bookkeeping of both, the condensed
band of linear models against a full factorisation per rotor angle, and a sample in a sine field whose core_loss windows
(Steinmetz, iGSE, Bertotti) must equal the closed form. The sector band: a quarter (antiperiodic sector) of a 4-pole
Halbach rotor in a slotless iron stator against the closed-form gap field, coil flux linkage and torque, stepped and
in the periodic steady state (harmonic balance with the band's exact order shift: back-EMF, mean torque and torque
waveform of a synchronous coil current), and with a three-phase belt winding the machine outputs (dq fluxes and
currents, dq against Maxwell torque, ripple, efficiency, k_e / k_t). The linear band: two coil sides on either side of
a straight gap against the Fourier series of their field and force, prescribed and dynamic; the same two sections as
rings about the axis on either side of a cylindrical gap against their Fourier-Bessel series, and that gap's block,
energy and field against each other. End stops and return spring: the motion alone under given forces in closed
form, and the linear band driven onto a stop and off it. Specs built fresh; registered by definition_transient."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec
from .selftests_transient import (_PHYSICS, _PM_ROTOR_RADIUS, _ROT_CENTRE, _ROT_ELEMENT, _ROT_RADII, _ROT_SIZE,
                                  _ROT_THICKNESS, _scalar_value, _spec)

_ENERGY_SCALARS = ('input_energy', 'magnetic_energy', 'energy_balance_error')
_ENERGY_TOLERANCE = 1e-8   # energy_balance_error / max(|input|, |stored|): exact up to the direct solves' round-off


def _derived(results, name):
    return float(results.summary()['derived'][name])   # float() also reads 'nan'


def _energy_values():
    return [_scalar_value(name, name) for name in _ENERGY_SCALARS]


def _check_energy(checks, label, results):
    scale = max(abs(_derived(results, 'input_energy')), abs(_derived(results, 'magnetic_energy')))
    checks.add_error(f'{label}_energy_balance', abs(_derived(results, 'energy_balance_error')) / scale,
                     _ENERGY_TOLERANCE, scale=scale)


# ---- shared rotor: a magnet disc (remanence along the rotor x, mu_dc 1) inside the band of selftests_transient ----
_MAG_REMANENCE = 0.01      # T: small against B0 so the magnet's own (image) torque stays ~1e-3 of the field torque
_MAG_FIELD = 2e5           # A/m, applied (B0 = 0.25 T)


def _stiffness() -> float:
    """k = B_r pi R^2 H0 L [N m / rad]: the dipole torque -k sin(theta - phi) of the magnet in the field at phi."""
    return (float(float32_value(_MAG_REMANENCE)) * math.pi * _PM_ROTOR_RADIUS ** 2 * _MAG_FIELD * _ROT_THICKNESS)


_NOMINAL_STIFFNESS = _MAG_REMANENCE * math.pi * _PM_ROTOR_RADIUS ** 2 * _MAG_FIELD * _ROT_THICKNESS


def _rotor_model(title, field_features, band, time_step, duration):
    cx, cy = _ROT_CENTRE
    geometry = [GeometrySpec('bore', 'circle', {'cx': cx, 'cy': cy, 'r': _ROT_RADII[1]}),
                GeometrySpec('rotor', 'circle', {'cx': cx, 'cy': cy, 'r': _ROT_RADII[0]}),
                GeometrySpec('magnet', 'circle', {'cx': cx, 'cy': cy, 'r': _PM_ROTOR_RADIUS})]
    band_values = {'centre_x': cx, 'centre_y': cy, 'inner_radius': _ROT_RADII[0], 'outer_radius': _ROT_RADII[1],
                   'motion': 'dynamic', **band}
    features = [*field_features, FeatureSpec('band', 'moving_band', [], band_values)]
    material = MaterialSpec('magnet', properties={'remanence_x': _MAG_REMANENCE}, selection=['magnet'])
    return _spec(title, _ROT_SIZE, features, _ROT_ELEMENT, [material], geometry,
                 {'time_step': time_step, 'thickness': _ROT_THICKNESS}, duration, derived_values=_energy_values())


# ---- magnetic_transient_rotor_pendulum ----
_PEN_PERIOD = 0.02                                                       # s, small-oscillation period sets J
_PEN_INERTIA = _NOMINAL_STIFFNESS * (_PEN_PERIOD / (2.0 * math.pi)) ** 2   # kg m^2
_PEN_ANGLE = 4.0                                                         # deg, released at rest
_PEN_STEP = 3e-4                                                         # s: (w dt)^2 / 3 = 3.0e-3 of the period
_PEN_DURATION = 0.027                                                    # s: past the 3rd zero crossing at 5 P / 4
_PEN_STIFFNESS_TOLERANCE = 2e-2   # P1 band traces of the polygonal disc (as the magnet rotor torque case) + images
_PEN_PERIOD_TOLERANCE = 1e-2      # against 2 pi sqrt(J / k): the stiffness error / 2 + backward Euler (w dt)^2 / 3
_PEN_DISCRETE_TOLERANCE = 2e-3    # against 2 pi dt / atan(w dt) with the measured stiffness: sin(theta) ~ theta0^2


def _pendulum_spec():
    field = [FeatureSpec('field', 'magnetic_field', ['y_lo', 'y_hi'], {'H_x': _MAG_FIELD, 'waveform': 'constant'}),
             FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi'])]
    band = {'inertia': _PEN_INERTIA, 'damping': 0.0, 'load_torque': '0', 'speed': 0.0, 'initial_angle': _PEN_ANGLE}
    return _rotor_model('Transient magnetics: magnet rotor swinging in a uniform field (dynamic band)', field, band,
                        _PEN_STEP, _PEN_DURATION)


def _zero_crossings(times, angles) -> list:
    """Times where the angle changes sign (linear interpolation between steps)."""
    crossings = []
    for (t0, a0), (t1, a1) in zip(zip(times, angles), zip(times[1:], angles[1:])):
        if a0 != 0.0 and a0 * a1 <= 0.0:
            crossings.append(t0 + (t1 - t0) * a0 / (a0 - a1))
    return crossings


def _check_pendulum(results_by_name):
    """The least-squares stiffness -sum T theta / sum theta^2 against B_r pi R^2 H0 L; the zero-crossing period against
    2 pi sqrt(J / k) and against the backward-Euler period 2 pi dt / atan(sqrt(k / J) dt) of the measured k; the
    energy balance."""
    results = results_by_name['run']
    band = results.result(_PHYSICS, 'band')
    times = [float(value) for value in band['x']]
    angles = [math.radians(float(value)) for value in band['series']['angle']]
    torques = [float(value) for value in band['series']['torque']]
    checks = SubChecks()
    stiffness = _stiffness()
    measured = -sum(t * a for t, a in zip(torques, angles)) / sum(a * a for a in angles)
    checks.add_relative('stiffness', measured, stiffness, _PEN_STIFFNESS_TOLERANCE)
    crossings = _zero_crossings(times, angles)
    checks.add('oscillates', len(crossings) >= 3, len(crossings))
    if len(crossings) >= 3:
        period = 2.0 * (crossings[-1] - crossings[0]) / (len(crossings) - 1)
        analytic = 2.0 * math.pi * math.sqrt(_PEN_INERTIA / stiffness)
        checks.add_relative('period', period, analytic, _PEN_PERIOD_TOLERANCE)
        omega_dt = math.sqrt(measured / _PEN_INERTIA) * _PEN_STEP
        checks.add_relative('period_backward_euler', period, 2.0 * math.pi * _PEN_STEP / math.atan(omega_dt),
                            _PEN_DISCRETE_TOLERANCE)
    _check_energy(checks, 'pendulum', results)
    return checks.result(stiffness=stiffness, inertia=_PEN_INERTIA)


# ---- magnetic_transient_synchronous_rotor ----
_SYNC_FREQUENCY = 25.0                                        # Hz of the rotating field: 1500 rpm, 40 ms
_SYNC_OMEGA = 2.0 * math.pi * _SYNC_FREQUENCY                 # rad/s
_SYNC_INERTIA = _NOMINAL_STIFFNESS / (4.0 * _SYNC_OMEGA) ** 2   # kg m^2: rotor swing ~4 omega_s
_SYNC_DAMPING = 0.25 * _NOMINAL_STIFFNESS / _SYNC_OMEGA       # N m s: b omega_s = k / 4
_SYNC_LOAD = 0.25 * _NOMINAL_STIFFNESS                        # N m: with the friction sin(delta) = 1/2
_SYNC_ANGLE = -30.0                                           # deg: started at the expected load angle
_SYNC_PERIODS = 2     # field periods run: the start-up swing decays as exp(-2 omega_s t); the checks use the last one
_SYNC_STEPS = 60                                              # per field period
_SYNC_SPEED_TOLERANCE = 1e-3     # mean speed over the last period (locked: delta returns to its value)
_SYNC_ANGLE_TOLERANCE = 2e-2     # sin(mean delta): P1 band traces (torque amplitude ~1e-2) + images
_SYNC_MOTION_TOLERANCE = 1e-6    # the summed backward-Euler equation of motion (angle_tolerance 1e-10 rad)


def _synchronous_spec():
    field = [FeatureSpec('field_x', 'magnetic_field', ['y_lo', 'y_hi'],
                         {'H_x': _MAG_FIELD, 'H_y': 0.0, 'waveform': 'sine', 'frequency': _SYNC_FREQUENCY,
                          'phase': 90.0}),
             FeatureSpec('field_y', 'magnetic_field', ['x_lo', 'x_hi'],
                         {'H_x': 0.0, 'H_y': _MAG_FIELD, 'waveform': 'sine', 'frequency': _SYNC_FREQUENCY,
                          'phase': 0.0})]
    band = {'inertia': _SYNC_INERTIA, 'damping': _SYNC_DAMPING, 'load_torque': f'{_SYNC_LOAD:.17g}',
            'speed': 60.0 * _SYNC_FREQUENCY, 'initial_angle': _SYNC_ANGLE}
    return _rotor_model('Transient magnetics: magnet rotor locked to a rotating field under load (dynamic band)',
                        field, band, 1.0 / (_SYNC_STEPS * _SYNC_FREQUENCY), _SYNC_PERIODS / _SYNC_FREQUENCY)


def _check_synchronous(results_by_name):
    """Over the last field period: mean speed (theta_end - theta_start) / dt_total against omega_s; sin of the mean
    load angle omega_s t - theta against (T_L + b omega_s) / k; the summed equation of motion J (omega_end -
    omega_start) + sum (b omega + T_L - T) dt = 0; the energy balance."""
    results = results_by_name['run']
    band = results.result(_PHYSICS, 'band')
    times = [float(value) for value in band['x']]
    angles = [math.radians(float(value)) for value in band['series']['angle']]
    speeds = [float(value) * 2.0 * math.pi / 60.0 for value in band['series']['speed']]
    torques = [float(value) for value in band['series']['torque']]
    start_time = times[-1] - 1.0 / _SYNC_FREQUENCY
    first = min(range(len(times)), key=lambda index: abs(times[index] - start_time))
    checks = SubChecks()
    span = times[-1] - times[first]
    mean_speed = (angles[-1] - angles[first]) / span
    checks.add_relative('mean_speed', mean_speed, _SYNC_OMEGA, _SYNC_SPEED_TOLERANCE)
    steps = range(first + 1, len(times))
    widths = [times[k] - times[k - 1] for k in steps]
    delta = sum((_SYNC_OMEGA * times[k] - angles[k]) * width for k, width in zip(steps, widths)) / span
    stiffness = _stiffness()
    expected = (_SYNC_LOAD + _SYNC_DAMPING * _SYNC_OMEGA) / stiffness
    checks.add_error('load_angle', abs(math.sin(delta) - expected), _SYNC_ANGLE_TOLERANCE, measured=math.sin(delta),
                     expected=expected)
    imbalance = _SYNC_INERTIA * (speeds[-1] - speeds[first]) + sum(
        (_SYNC_DAMPING * speeds[k] + _SYNC_LOAD - torques[k]) * width for k, width in zip(steps, widths))
    checks.add_error('equation_of_motion', abs(imbalance) / (stiffness * span), _SYNC_MOTION_TOLERANCE)
    _check_energy(checks, 'synchronous', results)
    mean_torque = sum(torque * width for torque, width in zip(torques[first + 1:], widths)) / span
    return checks.result(stiffness=stiffness, mean_torque=mean_torque)


# ---- magnetic_transient_condensed_band (CPU, no run): a polar mesh built here (equal rings of nodes), a magnet core on
# the rotor, one current-driven solid conductor with a bar on the rotor and one on the stator (its border row couples
# the two sides past the band) and an iron stator ring ----
_CB_RINGS = (5e-3, 10e-3, *_ROT_RADII, 22e-3, 30e-3)   # m, node rings about the axis; insulation on the last
_CB_NODES = 48                                         # per ring
_CB_TWIST = 0.3                                        # node spacings each ring is turned against the one inside it
_CB_SIGMA, _CB_IRON, _CB_REMANENCE = 5e6, 100.0, 0.5   # S/m (bars), mu_dc, T
_CB_CURRENT = 50.0                                     # A, constant
_CB_INERTIA, _CB_DAMPING, _CB_LOAD = 1e-6, 1e-6, 2e-4  # kg m^2, N m s, N m
_CB_SPEED, _CB_ANGLE = 3000.0, 10.0                    # rpm, deg (the start)
_CB_STEP, _CB_STEPS = 1e-4, 12                         # s; the condensed band takes over on the sixth angle
_CB_TEST_ANGLES = (0.3, 1.7, -2.4, 40.0)               # rad
_CB_SOLVE_TOLERANCE = 1e-9     # two direct solves of one operator: round-off x conditioning
_CB_ENERGY_TOLERANCE = 1e-10   # Fourier sum against A . K_band A / 2, whose terms cancel ~100-fold in the thin band
_CB_RUN_TOLERANCE = 1e-6       # the reference run recycles its factor to a residual of 1e-10


def _polar_mesh():
    """Triangles between the node rings of _CB_RINGS about _ROT_CENTRE, a fan around the axis."""
    from ...fem.mesh import build_triangle_mesh
    centre = np.array(_ROT_CENTRE)
    points = [centre[None, :]]
    following = (np.arange(_CB_NODES) + 1) % _CB_NODES
    own = np.arange(_CB_NODES)
    triangles = [np.column_stack([np.zeros(_CB_NODES, dtype=np.int64), 1 + own, 1 + following])]
    for ring, radius in enumerate(_CB_RINGS):
        angles = 2.0 * math.pi * (own + _CB_TWIST * ring) / _CB_NODES
        points.append(centre + radius * np.column_stack([np.cos(angles), np.sin(angles)]))
        if ring:
            inner = 1 + (ring - 1) * _CB_NODES
            outer = inner + _CB_NODES
            triangles += [np.column_stack([inner + own, outer + own, outer + following]),
                          np.column_stack([inner + own, outer + following, inner + following])]
    return build_triangle_mesh(np.concatenate(points), np.concatenate(triangles), window=(0.0, 0.0, *_ROT_SIZE))


def _condensed_band_physics(condense):
    """MagneticTransientFEMPhysics of the case after _CB_STEPS steps; condense False: every angle on the turned factor
    matrix."""
    from ...fem.domain import TriangleDomain
    from .materials import REMANENCE_ARRAYS
    from .solver_transient_fem import MagneticTransientFEMPhysics
    domain = TriangleDomain(_polar_mesh(), backend='cpu')
    physics = MagneticTransientFEMPhysics(domain, _CB_STEP, thickness=_ROT_THICKNESS)
    offset = domain.host_centroids(clamp_to_physical=False) - np.array(_ROT_CENTRE)
    radius, angle = np.hypot(offset[:, 0], offset[:, 1]), np.arctan2(offset[:, 1], offset[:, 0])
    stator_ring = radius > _CB_RINGS[4]
    bars = (((radius > _CB_RINGS[0]) & (radius < _CB_RINGS[1])) | stator_ring) & (angle > 0.0) & (angle < 0.5 * math.pi)
    domain.materials.add_properties(dict.fromkeys(REMANENCE_ARRAYS, 0.0))
    domain.materials.assign('remanence_x', radius < _CB_RINGS[0], _CB_REMANENCE)
    for axis in ('xx', 'yy'):
        domain.materials.assign(f'mu_dc_{axis}', stator_ring, _CB_IRON)
        domain.materials.assign(f'sigma_dc_{axis}', bars, _CB_SIGMA)
    physics.add_solid_conductor('bars', bars, drive='current', current=_CB_CURRENT, waveform='constant')
    physics.add_moving_band('band', _ROT_CENTRE, *_ROT_RADII, speed_rpm=_CB_SPEED, initial_angle=_CB_ANGLE,
                            motion='dynamic', inertia=_CB_INERTIA, damping=_CB_DAMPING,
                            load=lambda time, omega, theta: _CB_LOAD)
    physics._condense_bands = condense
    physics.finalize()
    for step in range(_CB_STEPS):
        physics.step(step * _CB_STEP, _CB_STEP)
    return physics


def _check_condensed_band(_):
    """At each test angle a random right-hand side solved on the condensed band against a full factorisation of the
    operator at that angle (fields, torque), the band energy against its matrix; the stepped run against the same run on
    the turned factor matrix (angles, torques, nodal A); the energy balance."""
    from scipy.sparse.linalg import spsolve
    physics, reference = _condensed_band_physics(True), _condensed_band_physics(False)
    checks = SubChecks()
    condensed, band = physics._condensed, physics.band
    checks.add('condensed_run', condensed is not None, physics.work_counters()['condensed_angles'])
    checks.add('reference_run', reference._condensed is None, reference.work_counters()['condensed_angles'])
    if condensed is None:
        return checks.result()
    rng = np.random.default_rng(11)
    rhs = rng.normal(size=physics._free.size + 1)   # the free dofs and the conductor's row
    scale, operator = physics._fem_operator
    field_errors, energy_errors, torques, expected_torques = [], [], [], []
    for theta in _CB_TEST_ANGLES:
        condensed.turn(theta)
        expected = spsolve(physics._free_block(operator + band.matrix(theta), scale).tocsc(), rhs)
        field_errors.append(np.linalg.norm(condensed.solve(rhs) - expected) / np.linalg.norm(expected))
        values = np.zeros(physics.dofs.n_dofs)
        values[physics._free] = expected[:-1]
        torques.append(condensed.torque(rhs, _ROT_THICKNESS))
        expected_torques.append(band.torque_of(values, theta, _ROT_THICKNESS))
        energy = 0.5 * float(values @ (band.matrix(theta) @ values))
        energy_errors.append(abs(band.energy_of(values, theta) - energy) / energy)
    checks.add_error('solve_against_full_factorisation', max(field_errors), _CB_SOLVE_TOLERANCE)
    checks.add_error('torque_against_full_factorisation',
                     float(np.abs(np.subtract(torques, expected_torques)).max() / np.abs(expected_torques).max()),
                     _CB_SOLVE_TOLERANCE)
    checks.add_error('band_energy', max(energy_errors), _CB_ENERGY_TOLERANCE)
    for name in ('angles', 'torques'):
        series, target = np.array(getattr(band, name)), np.array(getattr(reference.band, name))
        checks.add_error(f'run_{name}', float(np.abs(series - target).max() / np.abs(target).max()), _CB_RUN_TOLERANCE)
    checks.add_error('run_potential', float(np.linalg.norm(physics.values - reference.values)
                                            / np.linalg.norm(reference.values)), _CB_RUN_TOLERANCE)
    energies = physics.scalars()
    checks.add_error('energy_balance', abs(energies['energy_balance_error'])
                     / max(abs(energies['input_energy']), abs(energies['magnetic_energy'])), _ENERGY_TOLERANCE)
    return checks.result(torques=torques, amplitudes=band.amplitude_count)


# ---- magnetic_transient_sector_band (CPU, no run): one antiperiodic quarter of a 4-pole machine on a polar sector
# mesh built here: an ideal Halbach ring (M = M0 (cos p phi e_r - sin p phi e_phi), mu_dc 1: no field inside it in free
# space) on an air rotor, the band, a stator coil side in the air gap and a smooth iron ring (mu_dc 1000, insulation on
# its outer arc). The gap potential is A = (D r^-p + e r^p) sin(p (phi - theta)) with D = B_r (R2^(p+1) - R1^(p+1)) /
# (p + 1) of the ring and e = D R_s^-2p (1 + g) / (1 - g), g = (1 + c) / (mu_r (1 - c)), c = (R_o / R_s)^2p, the
# reflection by the iron ring (H_phi continuous at R_s, A = 0 at R_o) ----
_SB_POLE_PAIRS = 2                     # p: 4 poles, the quarter is one pole (antiperiodic ties, orders 2, 6, 10, ...)
_SB_COPIES = 4                         # sectors of the whole machine (360 / 90)
_SB_SEGMENTS = 24                      # arc segments of the quarter (3.75 deg): 12 orders kept per sector
_SB_RINGS = (2e-3, 4e-3, 6e-3, 8e-3, 9e-3, 10e-3, 11e-3, 12e-3, 13e-3, 14e-3, 15e-3, 16e-3, 19e-3, 22e-3)   # m
_SB_MAGNET = (8e-3, 12e-3)             # m: Halbach ring R1 .. R2
_SB_BAND = (13e-3, 14e-3)              # m: band circles
_SB_COIL_RADII = (14e-3, 16e-3)        # m: coil side between the band and the iron
_SB_COIL_ANGLES = (15.0, 75.0)         # deg
_SB_IRON = (16e-3, 22e-3)              # m: R_s .. R_o
_SB_IRON_MU = 1000.0
_SB_REMANENCE = 1.0                    # T
_SB_TURNS, _SB_CURRENT = 10, 100.0     # the torque run's constant coil current [A]
_SB_THICKNESS = 0.05                   # m
_SB_STEP, _SB_STEPS, _SB_SPEED = 1e-3, 6, 2500.0   # s, steps, rpm: 15 deg per step (the last ones condensed)
_SB_FLUX_TOLERANCE = 1e-2       # P1 on 1-3 mm rings and 3.75 deg segments, the polygonal circles, P0 magnetisation
_SB_HARMONIC_TOLERANCE = 1e-2   # the band's order-p amplitudes on both circles (P1 trace smoothing ~1.4e-3)
_SB_TORQUE_TOLERANCE = 2e-2     # whole machine: copies x I dlambda/dtheta (+ the discrete cogging)


def _sector_mesh():
    """Triangles of the quarter disc between the rings of _SB_RINGS about the origin (a fan around it), nodes on both
    cuts exactly on x = 0 / y = 0; window the square of the outer radius."""
    from ...fem.mesh import build_triangle_mesh
    count = _SB_SEGMENTS
    angles = 0.5 * math.pi * np.arange(count + 1) / count
    cosine, sine = np.cos(angles), np.sin(angles)
    cosine[-1], sine[0] = 0.0, 0.0
    own = np.arange(count)
    points = [np.zeros((1, 2))]
    triangles = [np.column_stack([np.zeros(count, dtype=np.int64), 1 + own, 2 + own])]
    for ring, radius in enumerate(_SB_RINGS):
        points.append(radius * np.column_stack([cosine, sine]))
        if ring:
            inner = 1 + (ring - 1) * (count + 1)
            outer = inner + count + 1
            triangles += [np.column_stack([inner + own, outer + own, outer + own + 1]),
                          np.column_stack([inner + own, outer + own + 1, inner + own + 1])]
    size = _SB_RINGS[-1]
    return build_triangle_mesh(np.concatenate(points), np.concatenate(triangles), window=(0.0, 0.0, size, size))


def _sector_band_run(current):
    """(physics, [(theta [rad], coil flux linkage [Wb], torque [N m], band amplitudes) per step]) of the quarter model
    with the coil at `current` [A]."""
    physics = _sector_band_physics(current)
    records = []
    for step in range(_SB_STEPS):
        physics.step(step * _SB_STEP, _SB_STEP)
        records.append((physics.band.theta, physics.coils[0].flux_linkage, physics.band.torque,
                        physics.band.amplitudes(physics.values)))
    return physics, records


def _sector_band_physics(current, waveform='constant', frequency=50.0, phase=0.0, coils=None):
    """The finalized quarter model with the coil at `current` [A] (waveform: as add_coil's): antiperiodic quarter-turn
    condition y_lo -> x_lo, then the coil and the band at _SB_SPEED. coils: ((name, (low, high) [deg], current,
    waveform, frequency, phase), ...) in place of the one coil over _SB_COIL_ANGLES."""
    from ...fem.domain import TriangleDomain
    from ...model.definition_periodic import periodic_condition
    from .materials import REMANENCE_ARRAYS
    from .solver_transient_fem import MagneticTransientFEMPhysics
    domain = TriangleDomain(_sector_mesh(), backend='cpu')
    physics = MagneticTransientFEMPhysics(domain, _SB_STEP, thickness=_SB_THICKNESS)
    centroids = domain.host_centroids(clamp_to_physical=False)
    radius, angle = np.hypot(centroids[:, 0], centroids[:, 1]), np.arctan2(centroids[:, 1], centroids[:, 0])
    magnet = (radius > _SB_MAGNET[0]) & (radius < _SB_MAGNET[1])
    turn = (_SB_POLE_PAIRS - 1) * angle   # M_x = M0 cos((p - 1) phi), M_y = -M0 sin((p - 1) phi)
    domain.materials.add_properties(dict.fromkeys(REMANENCE_ARRAYS, 0.0))
    domain.materials.assign('remanence_x', magnet, _SB_REMANENCE * np.cos(turn))
    domain.materials.assign('remanence_y', magnet, -_SB_REMANENCE * np.sin(turn))
    for axis in ('xx', 'yy'):
        domain.materials.assign(f'mu_dc_{axis}', radius > _SB_IRON[0], _SB_IRON_MU)
    size = _SB_RINGS[-1]
    physics.add_periodic_condition(periodic_condition(
        'sector', ('x_lo',), {'source_face': 'y_lo', 'periodicity': 'antiperiodic', 'transform': 'rotation',
                              'sector_angle': 360.0 / _SB_COPIES, 'cells': 1}, (0.0, 0.0, size, size)))
    for name, angles, amplitude, form, rate, shift in (coils or (('coil', _SB_COIL_ANGLES, current, waveform,
                                                                  frequency, phase),)):
        low, high = np.radians(angles)
        coil = (radius > _SB_COIL_RADII[0]) & (radius < _SB_COIL_RADII[1]) & (angle > low) & (angle < high)
        physics.add_coil(name, coil, turns=_SB_TURNS, current=amplitude, waveform=form, frequency=rate, phase=shift)
    physics.add_moving_band('band', (0.0, 0.0), *_SB_BAND, speed_rpm=_SB_SPEED)
    physics.finalize()
    return physics


def _sector_gap_terms() -> tuple:
    """(D, e) of the gap potential A = (D r^-p + e r^p) sin(p (phi - theta)) [Wb/m] (the header above)."""
    p = _SB_POLE_PAIRS
    (r1, r2), (r_s, r_o) = _SB_MAGNET, _SB_IRON
    dipole = _SB_REMANENCE * (r2 ** (p + 1) - r1 ** (p + 1)) / (p + 1)
    ratio = (r_o / r_s) ** (2 * p)
    g = (1.0 + ratio) / (_SB_IRON_MU * (1.0 - ratio))
    return dipole, dipole * r_s ** (-2 * p) * (1.0 + g) / (1.0 - g)


def _sector_gap(radius) -> float:
    """f(r) [Wb/m] of the gap potential A = f(r) sin(p (phi - theta))."""
    dipole, reflected = _sector_gap_terms()
    return dipole * radius ** -_SB_POLE_PAIRS + reflected * radius ** _SB_POLE_PAIRS


def _sector_linkage(theta, angles=_SB_COIL_ANGLES) -> tuple:
    """(lambda [Wb], dlambda/dtheta [Wb/rad]) of the coil over `angles` [deg]: N L (1 / S) int f(r) r dr int
    sin(p (phi - theta)) dphi."""
    p = _SB_POLE_PAIRS
    a, b = _SB_COIL_RADII
    low, high = np.radians(angles)
    dipole, reflected = _sector_gap_terms()
    radial = (dipole * (math.log(b / a) if p == 2 else (b ** (2 - p) - a ** (2 - p)) / (2 - p))
              + reflected * (b ** (p + 2) - a ** (p + 2)) / (p + 2))
    scale = _SB_TURNS * _SB_THICKNESS * radial / (0.5 * (high - low) * (b * b - a * a))
    linkage = scale * (math.cos(p * (low - theta)) - math.cos(p * (high - theta))) / p
    slope = scale * (math.sin(p * (low - theta)) - math.sin(p * (high - theta)))
    return linkage, slope


def _check_sector_band(_):
    """No current: the coil flux linkage at each rotor angle against the closed form, the band's order-p amplitudes
    on the rotor circle (rotor frame: -i f(r_inner)) and the stator circle (-i f(r_outer) exp(-i p theta)); with the
    coil current: the whole-machine torque against copies x I dlambda/dtheta; the orders of the band, the condensed
    angles and both energy balances."""
    checks = SubChecks()
    open_circuit, records = _sector_band_run(0.0)
    loaded, loaded_records = _sector_band_run(_SB_CURRENT)
    band = open_circuit.band
    checks.add('orders', band.orders(2).tolist() == [_SB_POLE_PAIRS, 3 * _SB_POLE_PAIRS] and not band.has_mean,
               band.orders(2).tolist())
    checks.add('condensed_angles', loaded.work_counters()['condensed_angles'] > 0,
               loaded.work_counters()['condensed_angles'])
    expected = [_sector_linkage(theta) for theta, *_ in records]
    scale = max(abs(linkage) for linkage, _ in expected)
    checks.add_error('flux_linkage', max(abs(record[1] - linkage) for record, (linkage, _) in zip(records, expected))
                     / scale, _SB_FLUX_TOLERANCE, scale=scale)
    half, count = band.amplitude_count // 2, band.harmonics
    rotor_exact = -1j * _sector_gap(_SB_BAND[0])
    rotor_errors, stator_errors = [], []
    for theta, _, _, amplitudes in records:
        rotor = amplitudes[0] + 1j * amplitudes[count]
        stator = amplitudes[half] + 1j * amplitudes[half + count]
        stator_exact = -1j * _sector_gap(_SB_BAND[1]) * np.exp(-1j * _SB_POLE_PAIRS * theta)
        rotor_errors.append(abs(rotor - rotor_exact) / abs(rotor_exact))
        stator_errors.append(abs(stator - stator_exact) / abs(stator_exact))
    checks.add_error('rotor_harmonic', max(rotor_errors), _SB_HARMONIC_TOLERANCE)
    checks.add_error('stator_harmonic', max(stator_errors), _SB_HARMONIC_TOLERANCE)
    torques = [_SB_COPIES * _SB_CURRENT * _sector_linkage(theta)[1] for theta, *_ in loaded_records]
    torque_scale = max(abs(torque) for torque in torques)
    checks.add_error('torque', max(abs(record[2] - torque) for record, torque in zip(loaded_records, torques))
                     / torque_scale, _SB_TORQUE_TOLERANCE, scale=torque_scale)
    for label, physics in (('open_circuit', open_circuit), ('loaded', loaded)):
        energies = physics.scalars()
        checks.add_error(f'{label}_energy_balance', abs(energies['energy_balance_error'])
                         / max(abs(energies['input_energy']), abs(energies['magnetic_energy'])), _ENERGY_TOLERANCE)
    return checks.result(linkages=[record[1] for record in records], torques=[record[2] for record in loaded_records])


# ---- magnetic_transient_periodic_sector_band (CPU, no run): the quarter machine above in the periodic steady state
# (harmonic balance) at the constant speed _SB_SPEED: the band tone p f_m is the base frequency (the electrical one),
# the rotor's magnet field is dc in its frame and reaches the stator at the odd orders (shifts (2k - 1) m, m = 1) ----
_PB_HIGHEST = 7                  # kept orders 0..7 (the odd shift m = 1 keeps all of them; Woodbury dense LU)
_PB_SAMPLES = 64                 # samples of the closed-form phasors (exact for the pure order-1 linkage)
_PB_ENERGY_TOLERANCE = 1e-8      # Galerkin truncation keeps mean(i dlambda/dt) = mean torque x omega_m exact
_PB_GMRES_PER_NEWTON = 2         # the Woodbury preconditioner is exact for a linear model: ~1 GMRES iteration
_PB_OPTIONS = {'period': 0.0, 'highest_order': _PB_HIGHEST, 'harmonics': 'auto', 'time_points': 0, 'n_samples': 4,
               'newton_tolerance': 1e-10, 'newton_max_iterations': 10}


def _sector_phasors(electrical) -> tuple:
    """(Lambda, K) peak phasors at the electrical order of the coil flux linkage and of dlambda/dtheta over one
    electrical period (theta = omega_m t from 0, _sector_linkage)."""
    times = np.arange(_PB_SAMPLES) / (_PB_SAMPLES * electrical)
    omega_m = 2.0 * math.pi * _SB_SPEED / 60.0
    values = np.array([_sector_linkage(omega_m * time) for time in times])
    turn = np.exp(-2j * math.pi * electrical * times)
    return 2.0 * (values[:, 0] @ turn) / _PB_SAMPLES, 2.0 * (values[:, 1] @ turn) / _PB_SAMPLES


def _check_periodic_sector_band(_):
    """Open circuit: the base frequency = p f_m, the coil flux linkage and back-EMF fundamentals against the closed
    form; a synchronous sine coil current in phase with dlambda/dtheta: the mean torque against copies I |K| / 2 and the
    torque waveform against copies i(t) dlambda/dtheta; both energy balances (mechanical work included) and the
    Woodbury preconditioner's GMRES count."""
    checks = SubChecks()
    electrical = _SB_POLE_PAIRS * _SB_SPEED / 60.0
    omega = 2.0 * math.pi * electrical
    linkage, slope = _sector_phasors(electrical)
    open_circuit = _sector_band_physics(0.0)
    open_circuit.solve_periodic_steady_state(dict(_PB_OPTIONS))
    periodic = open_circuit._periodic
    checks.add_relative('base_frequency', periodic.base, electrical, 1e-12)
    fundamental = int(np.flatnonzero(periodic.orders == 1)[0])
    _, voltage, flux = periodic.coil_values[id(open_circuit.coils[0])]
    checks.add_error('flux_linkage', abs(flux[fundamental] - linkage) / abs(linkage), _SB_FLUX_TOLERANCE)
    checks.add_error('back_emf', abs(voltage[fundamental] - 1j * omega * linkage) / abs(omega * linkage),
                     _SB_FLUX_TOLERANCE)
    phase = math.degrees(float(np.angle(1j * slope)))   # sin(omega t + phase) = Re(-1j e^(1j phase) e^(i omega t))
    loaded = _sector_band_physics(_SB_CURRENT, 'sine', electrical, phase)
    loaded.solve_periodic_steady_state(dict(_PB_OPTIONS))
    band = loaded.band
    mean = _SB_COPIES * _SB_CURRENT * abs(slope) / 2.0
    checks.add_relative('mean_torque', loaded._periodic.band_torque, mean, _SB_TORQUE_TOLERANCE)
    omega_m = 2.0 * math.pi * _SB_SPEED / 60.0
    expected = [_SB_COPIES * _SB_CURRENT * math.sin(omega * time + math.radians(phase))
                * _sector_linkage(omega_m * time)[1] for time in band.times]
    peak = max(abs(value) for value in expected)
    checks.add_error('torque_waveform', max(abs(torque - value) for torque, value in zip(band.torques, expected))
                     / peak, _SB_TORQUE_TOLERANCE, scale=peak)
    for label, physics in (('open_circuit', open_circuit), ('loaded', loaded)):
        energies = physics.scalars()
        checks.add_error(f'{label}_energy_balance', abs(energies['energy_balance_error'])
                         / max(abs(energies['input_energy']), abs(energies['magnetic_energy'])), _PB_ENERGY_TOLERANCE)
        counters = physics.work_counters()
        checks.add(f'{label}_gmres', counters['periodic_gmres_iterations']
                   <= _PB_GMRES_PER_NEWTON * max(counters['periodic_newton_iterations'], 1),
                   (counters['periodic_gmres_iterations'], counters['periodic_newton_iterations']))
    return checks.result(mean_torque=loaded._periodic.band_torque, linkage=abs(flux[fundamental]))


# ---- magnetic_transient_machine_outputs (CPU, no run): the quarter machine above with a three-phase belt winding
# (one 22.5 deg coil per phase, centres 15 / 45 / 75 deg mech = axes -B / A / -C at p = 2, inside the cuts) in the
# periodic steady state; lambda_coil = K sin(p (c - theta)) (_sector_linkage), so phase A = K cos(theta_e) and the
# open-circuit d axis lies at electrical_offset 0 (180 deg for K < 0); whole machine Lambda = copies x K ----
_MO_BELTS = (('b', (3.75, 26.25)), ('a', (33.75, 56.25)), ('c', (63.75, 86.25)))   # deg mech
_MO_PHASES = 'A: a; B: -b; C: -c'
_MO_AXES = {'a': (0.0, 1.0), 'b': (120.0, -1.0), 'c': (240.0, -1.0)}   # coil -> (phase axis [deg elec], sign)
_MO_ALIGN_TOLERANCE = 2.0 * math.degrees(_SB_FLUX_TOLERANCE)   # deg: the flux alignment against the closed form
_MO_RIPPLE_TOLERANCE = 5e-2        # torque ripple / mean of the balanced sinusoidal machine (P1 band, polygonal circles)
_MO_EXACT_TOLERANCE = 1e-8         # i_d, i_q of the prescribed currents (exact harmonics)
_MO_BALANCE_TOLERANCE = 1e-6       # efficiency 1 and the power balance of the lossless model (Galerkin: exact)


def _machine_physics(current):
    """The quarter machine with q-axis currents of peak `current` [A] at p f_m: i_k = -I sin(theta_e - alpha_k)
    (i_d = 0, i_q = I at offset 0), each coil sign x its phase current."""
    electrical = _SB_POLE_PAIRS * _SB_SPEED / 60.0
    coils = []
    for name, angles in _MO_BELTS:
        axis, sign = _MO_AXES[name]
        coils.append((name, angles, current, 'sine', electrical, (180.0 if sign > 0.0 else 0.0) - axis))
    return _sector_band_physics(0.0, coils=tuple(coils))


def _check_machine_outputs(_):
    """Open circuit: psi_d / psi_q at offset 0, the flux alignment's offset, phase flux linkage, back-EMF and k_e
    against Lambda = copies x K, the cogging torque ~0; q-axis currents I: i_d / i_q, the Maxwell mean torque and the dq
    torque against (3 / 2) p Lambda I, the ripple, efficiency 1 and the power balance of the lossless model, k_t = (3 /
    2) k_e, the table and an i_q series."""
    from .machine_outputs import MachineOutputs, output_names
    checks = SubChecks()
    p = _SB_POLE_PAIRS
    centre = math.radians(45.0)
    K = _sector_linkage(centre - 0.5 * math.pi / p, _MO_BELTS[1][1])[0]   # signed peak of the drawn coil 'a'
    linkage = _SB_COPIES * K
    expected_offset = 0.0 if K > 0.0 else 180.0
    omega_m = 2.0 * math.pi * _SB_SPEED / 60.0
    open_circuit = _machine_physics(0.0)
    fixed = open_circuit.add_step_recorder(MachineOutputs('fixed', _MO_PHASES, p, alignment='offset'))
    aligned = open_circuit.add_step_recorder(MachineOutputs('aligned', _MO_PHASES, p, alignment='flux'))
    open_circuit.solve_periodic_steady_state(dict(_PB_OPTIONS))
    outputs = fixed.evaluate(open_circuit)
    values = outputs['values']
    checks.add('open_mode', outputs['mode'] == 'periodic_steady_state' and not outputs['warnings'],
               [outputs['mode'], outputs['warnings']])
    checks.add_relative('psi_d', values['psi_d'], linkage, _SB_FLUX_TOLERANCE)
    checks.add_error('psi_q', abs(values['psi_q']) / abs(linkage), _SB_FLUX_TOLERANCE)
    for phase in ('A', 'B', 'C'):
        checks.add_relative(f'{phase}_flux_linkage', values[f'{phase}_flux_linkage'], abs(linkage), _SB_FLUX_TOLERANCE)
    checks.add_relative('back_emf', values['A_back_emf'], p * omega_m * abs(linkage), _SB_FLUX_TOLERANCE)
    checks.add_relative('k_e', values['k_e'], p * abs(linkage), _SB_FLUX_TOLERANCE)
    flux = aligned.evaluate(open_circuit)['values']
    offset_error = abs((flux['electrical_offset'] - expected_offset + 180.0) % 360.0 - 180.0)
    checks.add_error('flux_alignment', offset_error, _MO_ALIGN_TOLERANCE, value=flux['electrical_offset'],
                     expected=expected_offset)
    checks.add_error('flux_alignment_psi_q', abs(flux['psi_q']) / abs(flux['psi_d']), 1e-12)
    torque = 1.5 * p * linkage * _SB_CURRENT
    checks.add_error('cogging_torque', values['cogging_torque'] / abs(torque), _SB_TORQUE_TOLERANCE,
                     value=values['cogging_torque'])
    loaded = _machine_physics(_SB_CURRENT)
    machine = loaded.add_step_recorder(MachineOutputs('machine', _MO_PHASES, p, alignment='offset'))
    loaded.solve_periodic_steady_state(dict(_PB_OPTIONS))
    outputs = machine.evaluate(loaded)
    loaded_values = outputs['values']
    checks.add('loaded_warnings', not outputs['warnings'], outputs['warnings'])
    checks.add_error('i_d', abs(loaded_values['i_d']) / _SB_CURRENT, _MO_EXACT_TOLERANCE)
    checks.add_relative('i_q', loaded_values['i_q'], _SB_CURRENT, _MO_EXACT_TOLERANCE)
    checks.add_relative('torque_mean', loaded_values['torque_mean'], torque, _SB_TORQUE_TOLERANCE)
    checks.add_relative('torque_dq', loaded_values['torque_dq'], torque, _SB_TORQUE_TOLERANCE)
    checks.add_error('torque_mismatch', loaded_values['torque_mismatch'], _SB_TORQUE_TOLERANCE)
    checks.add_error('torque_ripple', loaded_values['torque_ripple'] / abs(loaded_values['torque_mean']),
                     _MO_RIPPLE_TOLERANCE)
    checks.add_relative('mechanical_power', loaded_values['mechanical_power'],
                        loaded._periodic.band_torque * omega_m, 1e-12)
    # motoring P_mech / P_in or generating P_in / P_mech (K < 0): 1 either way without losses
    checks.add_relative('efficiency', loaded_values['efficiency'], 1.0, _MO_BALANCE_TOLERANCE)
    checks.add_error('power_balance', abs(loaded_values['power_balance_error'])
                     / abs(loaded_values['electrical_power']), _MO_BALANCE_TOLERANCE)
    checks.add_relative('k_t', loaded_values['k_t'], 1.5 * values['k_e'] * math.copysign(1.0, torque),
                        _SB_TORQUE_TOLERANCE + _SB_FLUX_TOLERANCE)
    result = machine.result(loaded)
    checks.add('table', len(result['rows']) == len(output_names(machine.phase_names)), len(result['rows']))
    times, series, _ = machine.series(loaded, 'i_q')
    checks.add('i_q_series', times.size == len(loaded.band.times)
               and float(np.max(np.abs(series - _SB_CURRENT))) <= _MO_EXACT_TOLERANCE * _SB_CURRENT,
               float(np.max(np.abs(series - _SB_CURRENT))))
    return checks.result(psi_d=values['psi_d'], torque_mean=loaded_values['torque_mean'],
                         torque_dq=loaded_values['torque_dq'], efficiency=loaded_values['efficiency'])


# ---- magnetic_transient_linear_band: a coil side on each side of a straight air gap, everything mu0, A = 0 on the two
# outer lines y = 0, H. In canonical coordinates (s along the motion, y across) a uniform J over s in [c - w / 2, c +
# w / 2] repeats as J(s) = J w / L (periodic only) + sum_n a_n cos(kappa (s - c)), a_n = 4 J sin(kappa w / 2) / (kappa
# L), kappa = 2 pi n / L (periodic) or (2 n - 1) pi / L (antiperiodic); between the coils
#     A = sum P_n cos(kappa (s - c_1)) sinh(kappa (H - y)) + R_n cos(kappa (s - c_2)) sinh(kappa y) + linear part,
# and the force on the upper coil along +s is -(L / (2 mu0)) sum kappa^2 sinh(kappa H) P_n R_n sin(kappa (c_2 - c_1))
# per metre depth (the lower one: minus that).
_LB_LENGTH, _LB_ACROSS = 20e-3, 20e-3             # m: L along the motion, H across it
_LB_GAP = (9e-3, 2e-3)                            # m: lower edge and height of the strip
_LB_COILS = (((4e-3, 9e-3), (4e-3, 7e-3), 100.0),      # (s range, y range [m], current [A]) of the lower ...
             ((11e-3, 16e-3), (13e-3, 16e-3), 80.0))   # ... and the upper coil side
_LB_TURNS, _LB_THICKNESS = 10, 0.05               # m
_LB_ORDERS = 40                                   # of the series (its terms fall as exp(-6 mm kappa))
_LB_CELL = 0.5e-3                                 # m, structured mesh of the scripted runs
_LB_ELEMENT = 1e-3                                # m, triangles of the model run
_LB_STEP, _LB_SPEED, _LB_START = 1e-3, 3.7, -1.3e-3   # s, m/s, m: prescribed, off the nodes, past the period
_LB_STEPS = 5
_LB_CELLS = 3                                     # periods of the dynamic run's machine
_LB_MASS, _LB_DAMPING, _LB_DYNAMIC_SPEED, _LB_DYNAMIC_STEPS = 1e-3, 0.05, 1.0, 3   # kg, N s/m, m/s
_LB_MODEL_TOLERANCE = 2e-2    # of the largest force: P1 on 1 mm triangles, (kappa dx)^2 over the decay path
_LB_FORCE_TOLERANCE = 1e-2    # the same on the 0.5 mm mesh
_LB_FIELD_TOLERANCE = 2e-2    # rms over the strip elements
_LB_SLOPE_TOLERANCE = 1e-5    # central difference of the band energy over 1e-4 rad
_LB_MOTION_TOLERANCE = 1e-6   # equation of motion at the accepted steps (position_tolerance 1e-12 m)


def _linear_load(time, v, x) -> float:
    return 0.02 + 0.01 * v + 5.0 * x


def _linear_terms(antiperiodic) -> tuple:
    """(kappa, P, R, dA/dy of the linear part) of the series above [Wb/m, T]."""
    order = np.arange(1, _LB_ORDERS + 1)
    kappa = ((2 * order - 1) if antiperiodic else 2 * order) * math.pi / _LB_LENGTH
    waves, means = [], []
    for upper, ((s0, s1), (y0, y1), current) in enumerate(_LB_COILS):
        density = _LB_TURNS * current / ((s1 - s0) * (y1 - y0))
        near, far = (_LB_ACROSS - y1, _LB_ACROSS - y0) if upper else (y0, y1)   # distances to the coil's own outer line
        amplitude = 4.0 * density * np.sin(0.5 * kappa * (s1 - s0)) / (kappa * _LB_LENGTH)
        waves.append(MU0 * amplitude * (np.cosh(kappa * far) - np.cosh(kappa * near))
                     / (kappa ** 2 * np.sinh(kappa * _LB_ACROSS)))
        means.append(0.5 * MU0 * density * (s1 - s0) / _LB_LENGTH * (far ** 2 - near ** 2))
    return kappa, *waves, 0.0 if antiperiodic else (means[1] - means[0]) / _LB_ACROSS


def _linear_centres(position, mover_side) -> tuple:
    """Centres [m] (lower, upper) of the coil sides along the motion, the mover displaced by `position`."""
    lower, upper = (0.5 * sum(coil[0]) for coil in _LB_COILS)
    return (lower + position, upper) if mover_side == 'below' else (lower, upper + position)


def _linear_force(position, mover_side, antiperiodic) -> float:
    """Force [N] on the mover along the motion, one drawn period."""
    kappa, lower, upper, _ = _linear_terms(antiperiodic)
    first, second = _linear_centres(position, mover_side)
    on_upper = -0.5 * _LB_LENGTH / MU0 * float(np.sum(kappa ** 2 * np.sinh(kappa * _LB_ACROSS) * lower * upper
                                                      * np.sin(kappa * (second - first))))
    return _LB_THICKNESS * (on_upper if mover_side == 'above' else -on_upper)


def _linear_field(s, y, position, mover_side, antiperiodic) -> tuple:
    """(dA/ds, dA/dy) [T] at the gap points (s, y)."""
    kappa, lower, upper, slope = _linear_terms(antiperiodic)
    first, second = _linear_centres(position, mover_side)
    s, y = np.asarray(s)[:, None], np.asarray(y)[:, None]
    down, up = kappa * (_LB_ACROSS - y), kappa * y
    along = -(kappa * (lower * np.sin(kappa * (s - first)) * np.sinh(down)
                       + upper * np.sin(kappa * (s - second)) * np.sinh(up))).sum(axis=1)
    across = (kappa * (upper * np.cos(kappa * (s - second)) * np.cosh(up)
                       - lower * np.cos(kappa * (s - first)) * np.cosh(down))).sum(axis=1)
    return along, across + slope


def _linear_band_spec():
    """The mover below, motion along x, antiperiodic (one pole pitch), prescribed speed."""
    x0, x1 = 0.0, _LB_LENGTH
    geometry = [GeometrySpec('gap', 'rectangle', {'x0': x0, 'y0': _LB_GAP[0], 'x1': x1, 'y1': sum(_LB_GAP)})]
    features = [FeatureSpec('pitch', 'periodic_condition', ['x_hi'],
                            {'source_face': 'x_lo', 'periodicity': 'antiperiodic', 'transform': 'translation'}),
                FeatureSpec('band', 'linear_moving_band', [],
                            {'direction': 'x', 'gap_position': _LB_GAP[0], 'gap_height': _LB_GAP[1],
                             'mover_side': 'below', 'speed': _LB_SPEED, 'initial_position': _LB_START})]
    for name, ((s0, s1), (y0, y1), current) in zip(('mover', 'stator'), _LB_COILS):
        geometry.append(GeometrySpec(name, 'rectangle', {'x0': s0, 'y0': y0, 'x1': s1, 'y1': y1}))
        features.append(FeatureSpec(f'coil_{name}', 'coil', [name], {'current': current, 'waveform': 'constant',
                                                                     'turns': _LB_TURNS}))
    names = ('band_force', 'band_position', 'band_speed')
    return _spec('Transient magnetics: linear motor air gap (translating band)', (_LB_LENGTH, _LB_ACROSS), features,
                 _LB_ELEMENT, [], geometry, {'time_step': _LB_STEP, 'thickness': _LB_THICKNESS},
                 _LB_STEPS * _LB_STEP, derived_values=[*_energy_values(),
                                                       *(_scalar_value(name, name) for name in names)])


def _linear_band_physics(direction, mover_side, antiperiodic, cells=1, tied=True, axisymmetric=False, **motion):
    """The finalized model on a structured mesh of _LB_CELL squares cut into triangles: canonical (s, y) = (x, y) for
    direction x, (y, x) for y. tied False: without the periodic condition. axisymmetric: y is the radius."""
    from ...fem.domain import TriangleDomain
    from ...fem.mesh import build_triangle_mesh
    from ...model.definition_periodic import periodic_condition
    from .solver_transient_fem import MagneticTransientFEMPhysics
    columns, rows = int(round(_LB_LENGTH / _LB_CELL)), int(round(_LB_ACROSS / _LB_CELL))
    s, y = np.meshgrid(_LB_LENGTH * np.arange(columns + 1) / columns, _LB_ACROSS * np.arange(rows + 1) / rows)
    order = [0, 1] if direction == 'x' else [1, 0]
    corner = (np.arange(rows)[:, None] * (columns + 1) + np.arange(columns)).ravel()
    above = corner + columns + 1
    triangles = np.concatenate([np.column_stack([corner, corner + 1, above + 1]),
                                np.column_stack([corner, above + 1, above])])
    window = (0.0, 0.0, *np.array([_LB_LENGTH, _LB_ACROSS])[order].tolist())
    mesh = build_triangle_mesh(np.column_stack([s.ravel(), y.ravel()])[:, order], triangles, window=window)
    domain = TriangleDomain(mesh, backend='cpu')
    physics = MagneticTransientFEMPhysics(domain, _LB_STEP, thickness=_LB_THICKNESS, axisymmetric=axisymmetric)
    if tied:
        physics.add_periodic_condition(periodic_condition(
            'period', (f'{direction}_hi',),
            {'source_face': f'{direction}_lo', 'periodicity': 'antiperiodic' if antiperiodic else 'periodic',
             'transform': 'translation', 'sector_angle': 90.0, 'cells': cells}, window))
    centre = domain.host_centroids(clamp_to_physical=False)[:, order]
    for name, ((s0, s1), (y0, y1), current) in zip(('lower', 'upper'), _LB_COILS):
        inside = (centre[:, 0] > s0) & (centre[:, 0] < s1) & (centre[:, 1] > y0) & (centre[:, 1] < y1)
        physics.add_coil(name, inside, turns=_LB_TURNS, current=current, waveform='constant')
    physics.add_linear_moving_band('band', direction, *_LB_GAP, mover_side, initial_position=_LB_START, **motion)
    physics.finalize()
    return physics


def _linear_field_error(physics, direction, mover_side, antiperiodic) -> float:
    """Relative rms error of the strip's (B_x, B_y) at the accepted step against the series: B = (dA/dy, -dA/dx) in
    model axes, axisymmetric the rings' (B_r, B_z)."""
    band = physics.band
    points = physics.domain.host_centroids(clamp_to_physical=False)[physics._band_elements]
    if physics.axisymmetric:
        exact = np.array(_ring_field(*points.T, band.position, mover_side, antiperiodic))
    else:
        order = [0, 1] if direction == 'x' else [1, 0]
        along, across = _linear_field(*points[:, order].T, band.position, mover_side, antiperiodic)
        exact = np.array([across, -along] if direction == 'x' else [along, -across])
    return float(np.linalg.norm(np.array(band.flux(physics.values, band.theta)) - exact) / np.linalg.norm(exact))


def _check_linear_motion(checks, physics, force, tolerance) -> tuple:
    """_LB_DYNAMIC_STEPS steps of a machine of _LB_CELLS periods by its equation of motion (_linear_load, _LB_MASS,
    _LB_DAMPING, from _LB_DYNAMIC_SPEED): the forces at the solved positions against force(position) [N per period]
    (tolerance: of the largest), the last one against the slope of the band energy at frozen flux, the equation of
    motion of each step, the energy balance; -> (positions, forces)."""
    band = physics.band
    for step in range(_LB_DYNAMIC_STEPS):
        physics.step(step * _LB_STEP, _LB_STEP)
    times, positions, speeds, forces = (np.array(series) for series in (band.times, band.angles, band.speeds,
                                                                        band.torques))
    exact = _LB_CELLS * np.array([force(position) for position in positions])
    scale = float(np.abs(exact).max())
    checks.add_error('dynamic_force', float(np.abs(forces - exact).max()) / scale, tolerance, scale=scale)
    turn = 1e-4   # rad
    slope = (band.energy_of(physics.values, band.theta + turn) - band.energy_of(physics.values, band.theta - turn))
    checks.add_error('force_energy_slope', abs(forces[-1] + _LB_CELLS * physics.depth * band.wavenumber * slope
                                               / (2.0 * turn)) / scale, _LB_SLOPE_TOLERANCE)
    before = np.concatenate(([_LB_DYNAMIC_SPEED], speeds[:-1]))
    loads = np.array([_linear_load(*state) for state in zip(times, speeds, positions)])
    residual = _LB_MASS * (speeds - before) / _LB_STEP - (forces - loads - _LB_DAMPING * speeds)
    checks.add_error('equation_of_motion', float(np.abs(residual).max()) / scale, _LB_MOTION_TOLERANCE)
    energies = physics.scalars()
    checks.add_error('dynamic_energy_balance', abs(energies['energy_balance_error'])
                     / max(abs(energies['input_energy']), abs(energies['magnetic_energy'])), _ENERGY_TOLERANCE)
    return positions, forces


def _check_linear_band(results_by_name):
    """The model run (mover below, along x, antiperiodic, prescribed): positions, forces, scalars, energy balance. The
    scripted runs: one step of the same machine for the field in the gap; the mover above, along y, periodic, cells 3,
    by its equation of motion: forces at the solved positions, the force against the slope of the band energy at frozen
    flux, the equation of motion of each step, the field, the energy balance; no periodic condition raises."""
    checks = SubChecks()
    results = results_by_name['run']
    result = results.result(_PHYSICS, 'band')
    positions, forces = (np.array(result['series'][name], dtype=np.float64) for name in ('position', 'force'))
    times = np.array(result['x'], dtype=np.float64)
    checks.add('steps', times.size == _LB_STEPS, int(times.size))
    checks.add_error('prescribed_position', float(np.abs(positions - _LB_START - _LB_SPEED * times).max()), 1e-9)
    exact = np.array([_linear_force(position, 'below', True) for position in positions])
    scale = float(np.abs(exact).max())
    checks.add_error('prescribed_force', float(np.abs(forces - exact).max()) / scale, _LB_MODEL_TOLERANCE, scale=scale)
    for name, value in (('band_force', forces[-1]), ('band_position', positions[-1]), ('band_speed', _LB_SPEED)):
        checks.add_relative(f'scalar_{name}', _derived(results, name), value, 1e-9)
    _check_energy(checks, 'prescribed', results)

    still = _linear_band_physics('x', 'below', True)
    still.step(0.0, _LB_STEP)
    checks.add_error('field_x_below_antiperiodic', _linear_field_error(still, 'x', 'below', True),
                     _LB_FIELD_TOLERANCE)

    physics = _linear_band_physics('y', 'above', False, cells=_LB_CELLS, speed=_LB_DYNAMIC_SPEED, motion='dynamic',
                                   mass=_LB_MASS, damping=_LB_DAMPING, load=_linear_load)
    positions, forces = _check_linear_motion(checks, physics,
                                             lambda position: _linear_force(position, 'above', False),
                                             _LB_FORCE_TOLERANCE)
    checks.add_error('field_y_above_periodic', _linear_field_error(physics, 'y', 'above', False),
                     _LB_FIELD_TOLERANCE)
    checks.add_raises('no_periodic_condition', lambda: _linear_band_physics('x', 'below', False, tied=False))
    return checks.result(positions=positions.tolist(), forces=forces.tolist())


# ---- magnetic_transient_cylindrical_band: the coil sections of the linear band as rings (s = z, y = r), A = 0 on the
# axis and at R = _LB_ACROSS. With the ring's harmonics a_n and mean a_0 = J w / L of J along z,
#     inner ring (r above it): A = mu0 sum a_n S_n cos(kappa (z - c_1)) V(kappa r) + mu0 a_0 s_0 (1 / r - r / R^2) / 2
#     outer ring (r below it): A = mu0 sum a_n T_n cos(kappa (z - c_2)) I1(kappa r) + mu0 a_0 t_0 r / 2
# with V = K1(kappa r) - I1(kappa r) K1(kappa R) / I1(kappa R), S_n = int I1 r dr, T_n = int V r dr, s_0 = int r^2 dr,
# t_0 = int (1 - r^2 / R^2) dr over the ring's radii, and the force on the outer ring along +z is
# -pi L mu0 sum kappa a_n1 a_n2 S_n T_n sin(kappa (c_2 - c_1)) per period.
_CB_GAUSS = 24            # points over a ring's radii (exact to round-off for its orders' exponentials)
_CB_SEGMENTS = (9, 12)    # segments of the mover / stator edge of the block check (no mesh)
_CB_POINTS = (16, 24)     # radial Gauss x axial points of its volume energy (exact for products of its 4 orders)
_CB_EXACT_TOLERANCE = 1e-10
_CB_FORCE_TOLERANCE = 2e-2    # of the largest force, P1 on the 0.5 mm mesh (A / r varies within the elements)
_CB_FIELD_TOLERANCE = 3e-2    # rms over the gap elements


def _ring_terms(antiperiodic) -> tuple:
    """(kappa, mu0 a_n S_n of the inner ring, mu0 a_n T_n of the outer one, V(r) and (1 / r) d(r V)/dr / kappa as
    functions of radii (m, 1), the mean parts' (mu0 a_0 s_0, mu0 a_0 t_0) (0 antiperiodic)) of the series above."""
    from scipy.special import iv, kv
    order = np.arange(1, _LB_ORDERS + 1)
    kappa = ((2 * order - 1) if antiperiodic else 2 * order) * math.pi / _LB_LENGTH
    image = kv(1, kappa * _LB_ACROSS) / iv(1, kappa * _LB_ACROSS)

    def outside(radius):
        return kv(1, kappa * radius) - image * iv(1, kappa * radius)

    def outside_axial(radius):
        return -kv(0, kappa * radius) - image * iv(0, kappa * radius)
    nodes, weights = np.polynomial.legendre.leggauss(_CB_GAUSS)
    waves, means = [], []
    for outer, ((s0, s1), (r0, r1), current) in enumerate(_LB_COILS):
        density = _LB_TURNS * current / ((s1 - s0) * (r1 - r0))
        radius = 0.5 * (r0 + r1) + 0.5 * (r1 - r0) * nodes
        weight = 0.5 * (r1 - r0) * weights
        profile = outside(radius[:, None]) if outer else iv(1, kappa * radius[:, None])
        amplitude = 4.0 * density * np.sin(0.5 * kappa * (s1 - s0)) / (kappa * _LB_LENGTH)
        waves.append(MU0 * amplitude * ((weight * radius) @ profile))
        square = 1.0 - (radius / _LB_ACROSS) ** 2 if outer else radius ** 2
        means.append(0.0 if antiperiodic else MU0 * density * (s1 - s0) / _LB_LENGTH * float(weight @ square))
    return kappa, *waves, outside, outside_axial, tuple(means)


def _ring_force(position, mover_side, antiperiodic) -> float:
    """Force [N] on the mover along +z, whole rings of one drawn period."""
    kappa, inner, outer, *_ = _ring_terms(antiperiodic)
    first, second = _linear_centres(position, mover_side)
    on_outer = -math.pi * _LB_LENGTH / MU0 * float(np.sum(kappa * inner * outer * np.sin(kappa * (second - first))))
    return on_outer if mover_side == 'above' else -on_outer


def _ring_field(r, z, position, mover_side, antiperiodic) -> tuple:
    """(B_r, B_z) [T] = (-dA/dz, (1 / r) d(r A)/dr) at the gap points (r, z)."""
    from scipy.special import iv
    kappa, inner, outer, outside, outside_axial, (inner_mean, outer_mean) = _ring_terms(antiperiodic)
    first, second = _linear_centres(position, mover_side)
    r, z = np.asarray(r)[:, None], np.asarray(z)[:, None]
    radial = (kappa * (inner * np.sin(kappa * (z - first)) * outside(r)
                       + outer * np.sin(kappa * (z - second)) * iv(1, kappa * r))).sum(axis=1)
    axial = (kappa * (inner * np.cos(kappa * (z - first)) * outside_axial(r)
                      + outer * np.cos(kappa * (z - second)) * iv(0, kappa * r))).sum(axis=1)
    return radial, axial + outer_mean - inner_mean / _LB_ACROSS ** 2


def _check_cylindrical_band(_):
    """No mesh: the band bound to two rows of nodes with arbitrary A, for both mover sides and both periodicities, its
    energy_of (at a displaced mover) against A . matrix A / 2 (D11, D12, D22 and the mean block) and against (1 / 2
    mu0) int |B|^2 r dr dz of the field it reports; A = r gives B_z = 2 T (the scale of the mean term). Then the ring
    pair stepped by its equation of motion, the inner one moving: force, slope of the energy, motion and balance
    (_check_linear_motion) and the field in the gap (its mean B_z included). A direction x raises."""
    from .moving_band import CylindricalMovingBand
    checks = SubChecks()
    lower, height = _LB_GAP
    nodes, weights = np.polynomial.legendre.leggauss(_CB_POINTS[0])
    radius, weight = lower + 0.5 * height * (1.0 + nodes), 0.5 * height * weights
    axial = _LB_LENGTH * (np.arange(_CB_POINTS[1]) + 0.5) / _CB_POINTS[1]
    points = np.column_stack([np.repeat(radius, axial.size), np.tile(axial, radius.size)])
    volume = np.repeat(weight * radius, axial.size) * _LB_LENGTH / axial.size   # r dr dz
    counts = [count + 1 for count in _CB_SEGMENTS]
    dofs = np.arange(sum(counts))
    values = np.cos(1.7 * dofs) + 0.4 * dofs / dofs.size   # no symmetry, a different mean on either edge
    theta = 0.7
    for mover_side, sign in (('below', 1.0), ('above', 1.0), ('above', -1.0)):
        edges = (lower, lower + height) if mover_side == 'below' else (lower + height, lower)
        rows = [np.column_stack([np.full(count, edge), np.linspace(0.0, _LB_LENGTH, count)])
                for count, edge in zip(counts, edges)]
        band = CylindricalMovingBand('band', 'y', lower, height, mover_side, 0.0, _LB_LENGTH, sign)
        band.bind(dofs[:counts[0]], rows[0], dofs[counts[0]:], rows[1], dofs.size, points)
        energy = band.energy_of(values, theta)
        label = f"{mover_side}_{'periodic' if sign > 0.0 else 'antiperiodic'}"
        checks.add_relative(f'block_energy_{label}', 0.5 * float(values @ (band.matrix(theta) @ values)), energy,
                            _CB_EXACT_TOLERANCE)
        B_r, B_z = band.flux(values, theta)
        checks.add_relative(f'field_energy_{label}', 0.5 / MU0 * float(volume @ (B_r ** 2 + B_z ** 2)), energy,
                            _CB_EXACT_TOLERANCE)

        if sign > 0.0:
            B_r, B_z = band.flux(np.repeat(edges, counts), theta)
            checks.add_error(f'uniform_field_{mover_side}', float(max(np.abs(B_r).max(), np.abs(B_z - 2.0).max())),
                             _CB_EXACT_TOLERANCE)

    physics = _linear_band_physics('y', 'below', False, cells=_LB_CELLS, axisymmetric=True, speed=_LB_DYNAMIC_SPEED,
                                   motion='dynamic', mass=_LB_MASS, damping=_LB_DAMPING, load=_linear_load)
    positions, forces = _check_linear_motion(checks, physics, lambda position: _ring_force(position, 'below', False),
                                             _CB_FORCE_TOLERANCE)
    checks.add_error('gap_field', _linear_field_error(physics, 'y', 'below', False), _CB_FIELD_TOLERANCE)
    checks.add_raises('direction_x', lambda: CylindricalMovingBand('band', 'x', lower, height, 'below', 0.0,
                                                                   _LB_LENGTH))
    return checks.result(positions=positions.tolist(), forces=forces.tolist())


# ---- magnetic_transient_band_travel: end stops and return spring of a linear mover, the force given per step (no
# field) but in the last part. Rebounds: pressed by F from rest over d, impact after t1 = sqrt(2 m d / F), the n-th
# rebound rises e^2n d and lasts 2 e^n t1, rest after t1 (1 + e) / (1 - e). Spring: x = x_e + (x_0 - x_e) cos(w_s t),
# x_e = (F - P) / k.
_TR_MASS, _TR_TRAVEL = 0.02, 1e-3             # kg, m
_TR_PRESS, _TR_RESTITUTION = 4.0, 0.6         # N: rest after 4 t1
_TR_IMPACTS = 21                              # 0.36^21 d is the first rebound below the 1e-12 m tolerance
_TR_STIFFNESS, _TR_PRELOAD = 4e3, 2.0         # N/m, N: w_s = 447 rad/s, 6 N on the upper stop
_TR_PULL, _TR_RAMP = 10.0, 4500.0             # N, N/s: the pull ends _TR_HOLD steps after the start
_TR_STEP, _TR_HOLD, _TR_STEPS = 2e-4, 20, 70  # s
_TR_TURN, _TR_TURNS = 0.7, 27                 # rad of the free oscillation per step, steps (3 periods)
_TR_EXACT_TOLERANCE = 1e-8        # constant forces: parabolas to round-off and 1e-14 m per impact
_TR_SPRING_TOLERANCE = 2e-3       # of the travel: period error 0.04 (w_s dt)^2 = 3.2e-4 over 1 rad
_TR_OSCILLATION_TOLERANCE = 1e-2  # of the amplitude: 4.0e-4 of 18.9 rad
_TR_DAMPING_TOLERANCE = 2e-2      # of the method's own energy loss
_TR_ENERGY_TOLERANCE = 1e-4       # of the impact loss: 4.7e-7 per step of the oscillator's energy
_TR_BIAS, _TR_RELEASE = 20.0, 24.0   # N: the run with a field, pressed on its stop, then pulled off (field ~0.4 N)


def _travel_band(start=0.0, speed=0.0, **travel):
    from .moving_band import LinearMovingBand
    return LinearMovingBand('band', 'x', 0.0, 1e-3, 'below', 0.0, 0.05, speed=speed, initial_position=start,
                            motion='dynamic', mass=_TR_MASS, travel=travel)


def _fly(band, force, time_step, steps, first=0) -> None:
    """`steps` accepted steps under force(t) [N] (rotor: [N m]) of the step end, its work booked as T dx."""
    for step in range(first, first + steps):
        time = (step + 1) * time_step
        torque = force(time) / (band.wavenumber if band.linear else 1.0)
        motion = band.travel_after(time, time_step, torque)
        band.mechanical_work += torque * (motion.theta - band.theta)
        band.commit(time, time_step, motion.theta, motion.speed, torque, motion)


def _rebound_position(time) -> float:
    acceleration = _TR_PRESS / _TR_MASS
    half = math.sqrt(2.0 * _TR_TRAVEL / acceleration)   # t1, then half of each rebound
    if time <= half:
        return 0.5 * acceleration * time ** 2
    time -= half
    for _ in range(2 * _TR_IMPACTS):
        half *= _TR_RESTITUTION
        if time <= 2.0 * half:
            return _TR_TRAVEL - 0.5 * acceleration * time * (2.0 * half - time)
        time -= 2.0 * half
    return _TR_TRAVEL


def _check_travel_mechanics(checks) -> None:
    """The parts without a field."""
    from .moving_band import MovingBand
    band = _travel_band(upper_stop=_TR_TRAVEL, restitution=_TR_RESTITUTION)
    first = math.sqrt(2.0 * _TR_TRAVEL * _TR_MASS / _TR_PRESS)
    _fly(band, lambda time: _TR_PRESS, 0.23 * first, 20)
    exact = np.array([_rebound_position(time) for time in band.times])
    work = _TR_PRESS * _TR_TRAVEL
    checks.add_error('rebound_positions', float(np.abs(np.array(band.angles) - exact).max()) / _TR_TRAVEL,
                     _TR_EXACT_TOLERANCE)
    checks.add('rebound_no_overshoot', max(band.angles) <= _TR_TRAVEL * (1.0 + 1e-14), max(band.angles))
    checks.add('rebound_impacts', band.impacts == _TR_IMPACTS, band.impacts)
    checks.add_relative('rebound_loss', band.impact_loss, work, _TR_EXACT_TOLERANCE)
    checks.add_error('rebound_energy', abs(band.motion_dissipation) / work, _TR_EXACT_TOLERANCE)
    checks.add_relative('rebound_contact', band.contacts[-1], -_TR_PRESS, _TR_EXACT_TOLERANCE)

    band = _travel_band(speed=5.0, lower_stop=-_TR_TRAVEL, upper_stop=_TR_TRAVEL, restitution=1.0)
    _fly(band, lambda time: 0.0, 7.3e-4, 40)   # nearly two impacts per step
    phase = np.mod(5.0 * np.array(band.times) + _TR_TRAVEL, 4.0 * _TR_TRAVEL)
    exact = _TR_TRAVEL - np.abs(phase - 2.0 * _TR_TRAVEL)
    checks.add_error('elastic_positions', float(np.abs(np.array(band.angles) - exact).max()) / _TR_TRAVEL,
                     _TR_EXACT_TOLERANCE)
    checks.add_relative('elastic_kinetic_energy', band.kinetic_energy, 0.5 * _TR_MASS * 25.0, _TR_EXACT_TOLERANCE)

    rate = math.sqrt(_TR_STIFFNESS / _TR_MASS)
    spring = {'spring_stiffness': _TR_STIFFNESS, 'spring_preload': _TR_PRELOAD}
    band = _travel_band(lower_stop=0.0, upper_stop=_TR_TRAVEL, **spring)

    def pull(time):
        return min(_TR_PULL, max(0.0, _TR_PULL - _TR_RAMP * (time - _TR_HOLD * _TR_STEP)))
    _fly(band, pull, _TR_STEP, _TR_HOLD)
    centre = (_TR_PULL - _TR_PRELOAD) / _TR_STIFFNESS
    exact = np.array([_TR_TRAVEL if rate * time > math.acos(1.0 - _TR_TRAVEL / centre)
                      else centre * (1.0 - math.cos(rate * time)) for time in band.times])
    checks.add_error('pull_in_positions', float(np.abs(np.array(band.angles) - exact).max()) / _TR_TRAVEL,
                     _TR_SPRING_TOLERANCE)
    stored = _TR_PRELOAD * _TR_TRAVEL + 0.5 * _TR_STIFFNESS * _TR_TRAVEL ** 2
    loss = _TR_PULL * _TR_TRAVEL - stored
    checks.add_relative('pull_in_loss', band.impact_loss, loss, _TR_ENERGY_TOLERANCE)
    checks.add_relative('pull_in_spring_energy', band.scalars()['spring_energy'], stored, _TR_EXACT_TOLERANCE)
    saved = band.state()
    _fly(band, pull, _TR_STEP, _TR_STEPS - _TR_HOLD, _TR_HOLD)
    contacts, positions = np.array(band.contacts), np.array(band.angles)
    release = stored / _TR_TRAVEL + 0.5 * _TR_STIFFNESS * _TR_TRAVEL   # P + k d: 6 N
    held = np.array([pull(time) for time in band.times[_TR_HOLD:_TR_HOLD + 4]])   # the pull passes 6 N in the fifth
    checks.add_error('holding_force', float(np.abs(contacts[_TR_HOLD:_TR_HOLD + 4] + held - release).max()) / release,
                     _TR_EXACT_TOLERANCE)
    checks.add('release_step', bool(contacts[_TR_HOLD + 4] == 0.0 and positions[_TR_HOLD + 4] < positions[_TR_HOLD]),
               positions[_TR_HOLD + 4])
    checks.add('returned', bool(positions[-1] == 0.0 and band.impacts == 2), positions[-1])
    checks.add_relative('return_contact', contacts[-1], _TR_PRELOAD, _TR_EXACT_TOLERANCE)
    checks.add_error('return_energy', abs(band.motion_dissipation) / band.impact_loss, _TR_ENERGY_TOLERANCE)
    end = band.state()
    band.restore(saved)
    _fly(band, pull, _TR_STEP, _TR_STEPS - _TR_HOLD, _TR_HOLD)
    checks.add('restored', band.state() == end)

    band = _travel_band(start=_TR_TRAVEL, **spring)
    _fly(band, lambda time: 0.0, _TR_TURN / rate, _TR_TURNS)
    amplitude = _TR_TRAVEL + _TR_PRELOAD / _TR_STIFFNESS
    exact = amplitude * np.cos(rate * np.array(band.times)) - _TR_PRELOAD / _TR_STIFFNESS
    checks.add_error('oscillation', float(np.abs(np.array(band.angles) - exact).max()) / amplitude,
                     _TR_OSCILLATION_TOLERANCE)
    flights = _TR_TURN * _TR_TURNS / 0.1   # band_travel._SPRING_PHASE rad each
    expected = flights * (1.0 - math.sqrt(0.5)) ** 4 * 0.1 ** 4 * 0.5 * _TR_STIFFNESS * amplitude ** 2
    checks.add_relative('oscillation_loss', band.motion_dissipation, expected, _TR_DAMPING_TOLERANCE)

    rotor = MovingBand('rotor', (0.0, 0.0), 0.01, 0.011, motion='dynamic', inertia=1e-5, travel={'upper_stop': 10.0})
    _fly(rotor, lambda time: 0.2, 1e-3, 10)
    values = rotor.scalars()
    checks.add_relative('rotor_angle', values['angle'], 10.0, _TR_EXACT_TOLERANCE)
    checks.add_relative('rotor_contact', values['contact_torque'], -0.2, _TR_EXACT_TOLERANCE)

    for name, travel in (('order', {'lower_stop': 1e-3, 'upper_stop': 0.0}), ('start', {'lower_stop': 1e-4}),
                         ('restitution', {'upper_stop': 1e-3, 'restitution': 1.2})):
        checks.add_raises(f'refused_{name}', lambda travel=travel: _travel_band(**travel))
    checks.add_raises('refused_prescribed', lambda: MovingBand('rotor', (0.0, 0.0), 0.01, 0.011,
                                                               travel={'upper_stop': 10.0}))


def _check_band_travel(_):
    """No run. The mechanics alone (_check_travel_mechanics), the model layer's validation and scalar names, then the
    coil pair of the linear band with a field: a preload drives the mover onto its stop in the first step, a load pulls
    it off in the third."""
    from .definition_band_travel import travel_issues, travel_scalar_names
    checks = SubChecks()
    _check_travel_mechanics(checks)

    params = {'motion': 'dynamic', 'initial_position': 0.0, 'lower_stop': 1e-3, 'upper_stop': 2e-3, 'restitution': 0.0,
              'spring_stiffness': 0.0, 'spring_preload': 0.0}
    feature = FeatureSpec('band', 'linear_moving_band', [], params)
    checks.add('validation_start_outside', [issue.level for issue in travel_issues((), feature, params, True)]
               == ['error'])
    checks.add('validation_sound', not travel_issues((), feature, {**params, 'initial_position': 1e-3}, True))

    stop = _LB_START + 0.4e-3
    physics = _linear_band_physics(
        'x', 'below', False, cells=_LB_CELLS, speed=_LB_DYNAMIC_SPEED, motion='dynamic', mass=_LB_MASS,
        load=lambda time, v, x: _TR_RELEASE if time > 2.1 * _LB_STEP else 0.0,
        travel={'upper_stop': stop, 'spring_preload': -_TR_BIAS})
    band = physics.band
    for step in range(3):
        physics.step(step * _LB_STEP, _LB_STEP)
        if step == 1:
            checks.add('field_solves_on_stop', band.motion_iterations == 2, band.motion_iterations)
    forces, positions, contacts = (np.array(series) for series in (band.torques, band.angles, band.contacts))
    checks.add_error('field_stop_position', float(np.abs(positions[:2] - stop).max()), 1e-15)
    checks.add_error('field_contact', float(np.abs(contacts[:2] + forces[:2] + _TR_BIAS).max()) / _TR_BIAS,
                     _TR_EXACT_TOLERANCE)
    checks.add_relative('field_impact_loss', band.impact_loss, 0.5 * _LB_MASS * _LB_DYNAMIC_SPEED ** 2
                        + (forces[0] + _TR_BIAS) * (stop - _LB_START), _TR_EXACT_TOLERANCE)
    released = 0.5 * (forces[2] + _TR_BIAS - _TR_RELEASE) / _LB_MASS * _LB_STEP ** 2
    checks.add_error('field_released', abs(positions[2] - stop - released) / abs(released), _TR_EXACT_TOLERANCE)
    values = physics.scalars()
    checks.add('scalar_names', all(f'band_{name}' in values for name in travel_scalar_names(feature, True)))
    checks.add_error('field_energy_balance', abs(values['energy_balance_error'])
                     / max(abs(values['input_energy']), abs(values['magnetic_energy'])), _ENERGY_TOLERANCE)
    return checks.result(positions=positions.tolist(), forces=forces.tolist(), contacts=contacts.tolist())


# ---- magnetic_transient_core_loss ----
_CL_SIZE = (4e-3, 4e-3)            # m: H_x applied on y_lo / y_hi, perfect magnetic conductor on x_lo / x_hi
_CL_MU = 1000.0                    # mu_dc of the sample (no sigma: each step static)
_CL_FIELD = 800.0                  # A/m, amplitude: B = mu0 mu H0 ~ 1.005 T
_CL_FREQUENCY = 50.0               # Hz
_CL_STEPS = 200                    # per period
_CL_THICKNESS = 0.01               # m
_CL_REGIONS = {'part_a': (0.0, 1e-3), 'part_b': (1e-3, 2e-3), 'part_c': (2e-3, 4e-3)}   # m, x ranges (full height)
_CL_FEATURES = (('loss_steinmetz', 'steinmetz', 'part_a'), ('loss_igse', 'igse', 'part_b'),
                ('loss_bertotti', 'bertotti', 'part_c'))
_CL_COEFFICIENTS = {'k_h': 150.0, 'alpha': 1.5, 'beta': 2.2, 'k_c': 0.5, 'k_e': 2.0}
_CL_TOLERANCE = 1e-3               # sampled sine (~(pi / N)^2 in the iGSE / excess means)


def _core_loss_spec():
    period = 1.0 / _CL_FREQUENCY
    geometry = [GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x1, 'y1': _CL_SIZE[1]})
                for name, (x0, x1) in _CL_REGIONS.items()]
    features = [FeatureSpec('drive', 'magnetic_field', ['y_lo', 'y_hi'],
                            {'H_x': _CL_FIELD, 'waveform': 'sine', 'frequency': _CL_FREQUENCY}),
                FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi'])]
    for name, model, region in _CL_FEATURES:
        values = {'model': model, 'period': period, **_CL_COEFFICIENTS}
        if model != 'bertotti':
            values.update(k_c=0.0, k_e=0.0)
        features.append(FeatureSpec(name, 'core_loss', [region], values))
    return _spec('Transient magnetics: core loss of a sample in a sine field', _CL_SIZE, features, 1e-3,
                 [MaterialSpec('steel', properties={'mu_dc': _CL_MU}, selection=['all'])], geometry,
                 {'time_step': period / _CL_STEPS, 'thickness': _CL_THICKNESS}, 2.5 * period,
                 derived_values=[*_energy_values(), *(_scalar_value(name, f'{name}_loss') for name, _, _ in
                                                      _CL_FEATURES)])


def _check_core_loss(results_by_name):
    """Each <feature>_loss of the window [T, 2T] against density x area x thickness: k_h f^alpha B^beta (+ k_c f^2 B^2
    + k_e f^1.5 B^1.5 for bertotti) at B = mu0 mu H0; the energy balance."""
    results = results_by_name['run']
    c = _CL_COEFFICIENTS
    peak = MU0 * float(float32_value(_CL_MU)) * _CL_FIELD
    f = _CL_FREQUENCY
    checks = SubChecks()
    for name, model, region in _CL_FEATURES:
        density = c['k_h'] * f ** c['alpha'] * peak ** c['beta']
        if model == 'bertotti':
            density += c['k_c'] * f ** 2 * peak ** 2 + c['k_e'] * f ** 1.5 * peak ** 1.5
        x0, x1 = _CL_REGIONS[region]
        expected = density * (x1 - x0) * _CL_SIZE[1] * _CL_THICKNESS
        checks.add_relative(name, _derived(results, name), expected, _CL_TOLERANCE)
    _check_energy(checks, 'core_loss', results)
    return checks.result(peak_flux_density=peak)


_COEFFICIENT_TEXT = ', '.join(f'{key} {value:g}' for key, value in _CL_COEFFICIENTS.items())

TRANSIENT_MOTION_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_transient_condensed_band',
        label='Magnetic fields transient: condensed moving band against a full factorisation per rotor angle',
        description=(f'CPU, no run: a polar triangle mesh ({len(_CB_RINGS)} rings of {_CB_NODES} nodes) with a magnet '
                     f'core ({_CB_REMANENCE:g} T) on the rotor, one current-driven solid conductor '
                     f'({_CB_CURRENT:g} A, sigma {_CB_SIGMA:g} S/m) with a bar on the rotor and one on the stator, an '
                     f'iron stator ring (mu_dc {_CB_IRON:g}) and a dynamic moving band, {_CB_STEPS} steps of '
                     f'{_CB_STEP:g} s. A random right-hand side solved on the condensed band at rotor angles '
                     f'{", ".join(f"{angle:g}" for angle in _CB_TEST_ANGLES)} rad against a full sparse factorisation '
                     f'there: solution and torque within {_CB_SOLVE_TOLERANCE:g}; the band energy of the Fourier '
                     f'amplitudes against A . K_band A / 2 ({_CB_ENERGY_TOLERANCE:g}); the stepped angles, torques and '
                     'potential against the same run that overwrites and refactorises (or recycles) the matrix per '
                     f'angle ({_CB_RUN_TOLERANCE:g}); energy_balance_error relative {_ENERGY_TOLERANCE:g}.'),
        specs=lambda: {}, check=_check_condensed_band),
    SelfTestCase(
        name='magnetic_transient_sector_band',
        label='Magnetic fields transient: moving band in an antiperiodic quarter of a 4-pole Halbach machine',
        description=(f'CPU, no run: a polar quarter-disc triangle mesh ({len(_SB_RINGS)} rings, {_SB_SEGMENTS} '
                     'segments) with the antiperiodic quarter-turn periodic_condition (y_lo -> x_lo about the '
                     f'origin, {_SB_COPIES} sectors, band orders 2, 6, 10, ...): an ideal Halbach ring '
                     f'({_SB_MAGNET[0] * 1e3:g} - {_SB_MAGNET[1] * 1e3:g} mm, remanence {_SB_REMANENCE:g} T, '
                     f'p = {_SB_POLE_PAIRS}) on an air rotor, the band {_SB_BAND[0] * 1e3:g} - {_SB_BAND[1] * 1e3:g} '
                     f'mm turning at {_SB_SPEED:g} rpm ({_SB_STEPS} steps of {_SB_STEP:g} s, 15 deg each; the last '
                     f'ones on the condensed band), a {_SB_TURNS}-turn coil side ({_SB_COIL_RADII[0] * 1e3:g} - '
                     f'{_SB_COIL_RADII[1] * 1e3:g} mm, {_SB_COIL_ANGLES[0]:g} - {_SB_COIL_ANGLES[1]:g} deg) and a '
                     f'smooth iron ring (mu_dc {_SB_IRON_MU:g}, {_SB_IRON[0] * 1e3:g} - {_SB_IRON[1] * 1e3:g} mm, '
                     'insulation outside). Closed form A = (D r^-p + e r^p) sin(p (phi - theta)) in the gap (D of the '
                     'Halbach ring, e the iron reflection): at zero current the coil flux linkage per angle '
                     f'({_SB_FLUX_TOLERANCE:g} of its peak) and the band amplitude of order p on the rotor and the '
                     f'stator circle ({_SB_HARMONIC_TOLERANCE:g}); at {_SB_CURRENT:g} A the whole-machine torque '
                     f'against {_SB_COPIES} x I dlambda/dtheta ({_SB_TORQUE_TOLERANCE:g} of its peak; no cogging in a '
                     f'slotless stator); energy_balance_error relative {_ENERGY_TOLERANCE:g} in both runs.'),
        specs=lambda: {}, check=_check_sector_band),
    SelfTestCase(
        name='magnetic_transient_periodic_sector_band',
        label='Magnetic fields transient: moving band in the periodic steady state of the antiperiodic Halbach quarter',
        description=('CPU, no run: the quarter machine of magnetic_transient_sector_band solved by '
                     f'solve_periodic_steady_state (highest_order {_PB_HIGHEST}, harmonics auto) with the band turning '
                     f'at {_SB_SPEED:g} rpm: the base frequency p f_m; at zero current the coil flux linkage and '
                     'back-EMF fundamentals against the closed-form phasors of lambda(omega_m t) '
                     f'({_SB_FLUX_TOLERANCE:g}); with a synchronous sine current ({_SB_CURRENT:g} A peak at p f_m, in '
                     f'phase with dlambda/dtheta) the mean torque against {_SB_COPIES} x I |K| / 2 (K the fundamental '
                     f'phasor of dlambda/dtheta) and the torque waveform against {_SB_COPIES} x i(t) dlambda/dtheta '
                     f'({_SB_TORQUE_TOLERANCE:g}); energy_balance_error (mechanical work included) relative '
                     f'{_PB_ENERGY_TOLERANCE:g} and at most {_PB_GMRES_PER_NEWTON} GMRES iterations per Newton step '
                     '(the Woodbury preconditioner is exact on the band coupling of a linear model) in both runs.'),
        specs=lambda: {}, check=_check_periodic_sector_band),
    SelfTestCase(
        name='magnetic_transient_machine_outputs',
        label='Magnetic fields transient: machine outputs (dq, torque, efficiency) of a three-phase Halbach quarter',
        description=('CPU, no run: the quarter machine of magnetic_transient_sector_band with three '
                     f'{_SB_TURNS}-turn belt coils ({", ".join(f"{low:g} - {high:g}" for _, (low, high) in _MO_BELTS)} '
                     f"deg, phases '{_MO_PHASES}') solved by solve_periodic_steady_state, machine_outputs.MachineOutputs "
                     'attached by add_step_recorder. Open circuit at alignment offset 0: psi_d against copies x K (K '
                     'the closed-form coil peak), psi_q ~0, phase flux linkage, back-EMF p omega_m Lambda and k_e = p '
                     f'Lambda ({_SB_FLUX_TOLERANCE:g}); alignment flux finds offset 0 (180 for K < 0) within '
                     f'{_MO_ALIGN_TOLERANCE:g} deg; the cogging torque ({_SB_TORQUE_TOLERANCE:g} of the loaded '
                     f'torque). q-axis sine currents of {_SB_CURRENT:g} A: i_d = 0, i_q = I ({_MO_EXACT_TOLERANCE:g}), '
                     'the Maxwell mean torque and the dq torque against (3 / 2) p Lambda I and their mismatch '
                     f'({_SB_TORQUE_TOLERANCE:g}), the ripple / mean ({_MO_RIPPLE_TOLERANCE:g}), efficiency 1 and '
                     f'the power balance of the lossless model ({_MO_BALANCE_TOLERANCE:g}), k_t = (3 / 2) k_e, the '
                     'table rows and the i_q series.'),
        specs=lambda: {}, check=_check_machine_outputs),
    SelfTestCase(
        name='magnetic_transient_linear_band',
        label='Magnetic fields transient: force and motion across a straight air gap (linear moving band)',
        description=(f'Two {_LB_TURNS}-turn coil sides ({_LB_COILS[0][2]:g} and {_LB_COILS[1][2]:g} A) on either side '
                     f'of a {_LB_GAP[1] * 1e3:g} mm strip in a {_LB_LENGTH * 1e3:g} x {_LB_ACROSS * 1e3:g} mm window, '
                     'A = 0 on the outer lines, against the Fourier series of their field and force. Model run '
                     f'({_LB_ELEMENT * 1e3:g} mm triangles; mover below, along x, antiperiodic, {_LB_SPEED:g} m/s from '
                     f'{_LB_START * 1e3:g} mm, {_LB_STEPS} steps): positions, force ({_LB_MODEL_TOLERANCE:g} of its '
                     f'peak), scalars, energy_balance_error ({_ENERGY_TOLERANCE:g}). No run, CPU, '
                     f'{_LB_CELL * 1e3:g} mm structured mesh: one step of the same machine and {_LB_DYNAMIC_STEPS} '
                     f'steps by the equation of motion (mover above, along y, periodic, cells {_LB_CELLS}): the gap '
                     f'field ({_LB_FIELD_TOLERANCE:g} rms), the force at the solved positions '
                     f'({_LB_FORCE_TOLERANCE:g}) and against -dE_band / dx at frozen flux ({_LB_SLOPE_TOLERANCE:g}), '
                     f'm dv/dt = F - F_load - b v per step ({_LB_MOTION_TOLERANCE:g}), the energy balance; a band '
                     'without a periodic condition raises.'),
        specs=lambda: {'run': _linear_band_spec()}, check=_check_linear_band),
    SelfTestCase(
        name='magnetic_transient_cylindrical_band',
        label='Magnetic fields transient: force and motion across a cylindrical air gap (tubular linear motor)',
        description=('No run, CPU, axisymmetric. The gap element of the linear moving band alone, bound to two rows of '
                     f'nodes at r = {_LB_GAP[0] * 1e3:g} and {sum(_LB_GAP) * 1e3:g} mm with arbitrary A_phi (mover '
                     'inside / outside, periodic / antiperiodic): its energy against its matrix and against the '
                     f'volume integral of its field, and B_z = 2 T for A_phi = r ({_CB_EXACT_TOLERANCE:g}). Two '
                     f'{_LB_TURNS}-turn coil rings '
                     f'({_LB_COILS[0][2]:g} A inside, {_LB_COILS[1][2]:g} A outside the gap) in a period of '
                     f'{_LB_LENGTH * 1e3:g} mm, A = 0 at r = {_LB_ACROSS * 1e3:g} mm, {_LB_CELL * 1e3:g} mm structured '
                     f'mesh, the inner one stepped {_LB_DYNAMIC_STEPS} times by its equation of motion (cells '
                     f'{_LB_CELLS}): the force at the solved positions ({_CB_FORCE_TOLERANCE:g}) and the gap field '
                     f'({_CB_FIELD_TOLERANCE:g} rms, uniform B_z included) against the Fourier-Bessel series, the '
                     f'force against -dE_band / dz at frozen flux ({_LB_SLOPE_TOLERANCE:g}), m dv/dt = F - F_load - b '
                     f'v per step ({_LB_MOTION_TOLERANCE:g}), the energy balance; a direction x raises.'),
        specs=lambda: {}, check=_check_cylindrical_band),
    SelfTestCase(
        name='magnetic_transient_band_travel',
        label='Magnetic fields transient: end stops and return spring of a moving band',
        description=(f'No run, CPU. The motion alone (no field, force given; {_TR_MASS:g} kg, {_TR_TRAVEL * 1e3:g} mm '
                     f'travel) in closed form: pressed on a stop with restitution {_TR_RESTITUTION:g} the parabolas of '
                     f'{_TR_IMPACTS} rebounds, their loss F d and rest; an elastic mover between two stops (triangle '
                     f'wave) ({_TR_EXACT_TOLERANCE:g}); pull-in against a spring ({_TR_SPRING_TOLERANCE:g} of the '
                     f'travel), holding force, release step, return and energy balance ({_TR_ENERGY_TOLERANCE:g}), '
                     f'restored state; the free oscillation ({_TR_OSCILLATION_TOLERANCE:g}) and its algorithmic '
                     f'damping ({_TR_DAMPING_TOLERANCE:g}); a rotor on an angular stop; refusals. With a field: the '
                     'coil pair of magnetic_transient_linear_band pressed onto a stop (one field solve per step), '
                     'its reaction and impact loss, pulled off by a load, the energy balance.'),
        specs=lambda: {}, check=_check_band_travel),
    SelfTestCase(
        name='magnetic_transient_core_loss',
        label='Magnetic fields transient: core loss of a sample in a sine field',
        description=(f'magnetic_fields_transient: a {_CL_SIZE[0] * 1e3:g} mm square sample (mu_dc {_CL_MU:g}, no '
                     f'sigma), H_x = {_CL_FIELD:g} sin(2 pi {_CL_FREQUENCY:g} t) A/m applied on y_lo / y_hi, perfect '
                     f'magnetic conductor x faces (uniform B), {_CL_STEPS} steps per period, 2.5 periods; three core '
                     f'thirds with core_loss steinmetz / igse / bertotti ({_COEFFICIENT_TEXT}, period 1 / f): each '
                     '<feature>_loss of the window [T, 2T] against k_h f^alpha B^beta (+ k_c f^2 B^2 + k_e f^1.5 '
                     f'B^1.5) x volume, tolerance {_CL_TOLERANCE:g} (the time-domain iGSE on a sine equals '
                     f'Steinmetz); energy_balance_error relative {_ENERGY_TOLERANCE:g}.'),
        specs=lambda: {'run': _core_loss_spec()}, check=_check_core_loss),
    SelfTestCase(
        name='magnetic_transient_rotor_pendulum',
        label='Magnetic fields transient: magnet rotor swinging in a uniform field (dynamic moving band)',
        description=(f'magnetic_fields_transient, the moving band of magnetic_transient_rotor_torque '
                     f'({_ROT_ELEMENT * 1e3:g} mm triangles) with motion dynamic: a magnet disc '
                     f'(r = {_PM_ROTOR_RADIUS * 1e3:g} mm, remanence_x '
                     f'{_MAG_REMANENCE:g} T) in H_x = {_MAG_FIELD:g} A/m, inertia J = k (P / 2 pi)^2 for P = '
                     f'{_PEN_PERIOD * 1e3:g} ms, k = B_r pi R^2 H0 L, released at rest from {_PEN_ANGLE:g} deg, '
                     f'time_step {_PEN_STEP:g} s for {_PEN_DURATION:g} s: the least-squares stiffness -sum T theta / '
                     f'sum theta^2 against k ({_PEN_STIFFNESS_TOLERANCE:g}), the zero-crossing period against 2 pi '
                     f'sqrt(J / k) ({_PEN_PERIOD_TOLERANCE:g}) and against the backward-Euler period 2 pi dt / '
                     f'atan(sqrt(k_measured / J) dt) ({_PEN_DISCRETE_TOLERANCE:g}), energy_balance_error relative '
                     f'{_ENERGY_TOLERANCE:g}.'),
        specs=lambda: {'run': _pendulum_spec()}, check=_check_pendulum),
    SelfTestCase(
        name='magnetic_transient_synchronous_rotor',
        label='Magnetic fields transient: magnet rotor locked to a rotating field under load (dynamic moving band)',
        description=(f'magnetic_fields_transient, the magnet rotor of magnetic_transient_rotor_pendulum '
                     f'({_ROT_ELEMENT * 1e3:g} mm triangles) in a field of {_MAG_FIELD:g} A/m rotating at {_SYNC_FREQUENCY:g} Hz '
                     '(H_x on the y faces at phase 90 deg, '
                     'H_y on the x faces at phase 0), J = k / (4 omega_s)^2, damping b = k / (4 omega_s), load '
                     'torque k / 4, started at the synchronous speed and the expected load angle, '
                     f'{_SYNC_PERIODS} field periods of {_SYNC_STEPS} steps: over the last one the mean speed against '
                     f'omega_s ({_SYNC_SPEED_TOLERANCE:g}), sin of the mean load angle against (T_L + b omega_s) / k = '
                     f'1/2 ({_SYNC_ANGLE_TOLERANCE:g}), the summed backward-Euler equation of motion '
                     f'({_SYNC_MOTION_TOLERANCE:g} of k x span) and energy_balance_error relative '
                     f'{_ENERGY_TOLERANCE:g}.'),
        specs=lambda: {'run': _synchronous_spec()}, check=_check_synchronous),
)
