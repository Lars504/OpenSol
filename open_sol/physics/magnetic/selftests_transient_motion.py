"""Self-tests of the dynamic moving band and the time-domain core loss of magnetic_fields_transient: a magnet rotor
swinging in a uniform field (pendulum: the stiffness against the dipole torque, the period against 2 pi sqrt(J / k) and
the backward-Euler period), a magnet rotor locked to a rotating field under load (synchronous speed, load angle
sin(delta) = (T_L + b omega_s) / k, the averaged equation of motion), the energy bookkeeping of both, and a sample in a
sine field whose core_loss windows (Steinmetz, iGSE, Bertotti) must equal the closed form. Specs built fresh;
registered by definition_transient."""
import math

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec
from .selftests_transient import (_PHYSICS, _PM_ROTOR_RADIUS, _ROT_CENTRE, _ROT_RADII, _ROT_SIZE, _ROT_THICKNESS,
                                  _scalar_value, _spec)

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
_MAG_STEP = 2e-4           # s


def _stiffness() -> float:
    """k = B_r pi R^2 H0 L [N m / rad]: the dipole torque -k sin(theta - phi) of the magnet in the field at phi."""
    return (float(float32_value(_MAG_REMANENCE)) * math.pi * _PM_ROTOR_RADIUS ** 2 * _MAG_FIELD * _ROT_THICKNESS)


_NOMINAL_STIFFNESS = _MAG_REMANENCE * math.pi * _PM_ROTOR_RADIUS ** 2 * _MAG_FIELD * _ROT_THICKNESS


def _rotor_model(title, field_features, band, duration):
    cx, cy = _ROT_CENTRE
    geometry = [GeometrySpec('bore', 'circle', {'cx': cx, 'cy': cy, 'r': _ROT_RADII[1]}),
                GeometrySpec('rotor', 'circle', {'cx': cx, 'cy': cy, 'r': _ROT_RADII[0]}),
                GeometrySpec('magnet', 'circle', {'cx': cx, 'cy': cy, 'r': _PM_ROTOR_RADIUS})]
    band_values = {'centre_x': cx, 'centre_y': cy, 'inner_radius': _ROT_RADII[0], 'outer_radius': _ROT_RADII[1],
                   'motion': 'dynamic', **band}
    features = [*field_features, FeatureSpec('band', 'moving_band', [], band_values)]
    material = MaterialSpec('magnet', properties={'remanence_x': _MAG_REMANENCE}, selection=['magnet'])
    return _spec(title, _ROT_SIZE, features, 1e-3, [material], geometry,
                 {'time_step': _MAG_STEP, 'thickness': _ROT_THICKNESS}, duration, derived_values=_energy_values())


# ---- magnetic_transient_rotor_pendulum ----
_PEN_PERIOD = 0.02                                                       # s, small-oscillation period sets J
_PEN_INERTIA = _NOMINAL_STIFFNESS * (_PEN_PERIOD / (2.0 * math.pi)) ** 2   # kg m^2
_PEN_ANGLE = 4.0                                                         # deg, released at rest
_PEN_DURATION = 0.05                                                     # s: 2.5 periods, 5 zero crossings
_PEN_STIFFNESS_TOLERANCE = 2e-2   # P1 band traces of the polygonal disc (as the magnet rotor torque case) + images
_PEN_PERIOD_TOLERANCE = 1e-2      # against 2 pi sqrt(J / k): the stiffness error / 2 + backward Euler (w dt)^2 / 3
_PEN_DISCRETE_TOLERANCE = 2e-3    # against 2 pi dt / atan(w dt) with the measured stiffness: sin(theta) ~ theta0^2


def _pendulum_spec():
    field = [FeatureSpec('field', 'magnetic_field', ['y_lo', 'y_hi'], {'H_x': _MAG_FIELD, 'waveform': 'constant'}),
             FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi'])]
    band = {'inertia': _PEN_INERTIA, 'damping': 0.0, 'load_torque': '0', 'speed': 0.0, 'initial_angle': _PEN_ANGLE}
    return _rotor_model('Transient magnetics: magnet rotor swinging in a uniform field (dynamic band)', field, band,
                        _PEN_DURATION)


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
        omega_dt = math.sqrt(measured / _PEN_INERTIA) * _MAG_STEP
        checks.add_relative('period_backward_euler', period, 2.0 * math.pi * _MAG_STEP / math.atan(omega_dt),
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
_SYNC_PERIODS = 3                                             # field periods run; the checks use the last one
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
                        field, band, _SYNC_PERIODS / _SYNC_FREQUENCY)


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
        description=(f'magnetic_fields_transient, the moving band of magnetic_transient_rotor_torque (1 mm triangles) '
                     f'with motion dynamic: a magnet disc (r = {_PM_ROTOR_RADIUS * 1e3:g} mm, remanence_x '
                     f'{_MAG_REMANENCE:g} T) in H_x = {_MAG_FIELD:g} A/m, inertia J = k (P / 2 pi)^2 for P = '
                     f'{_PEN_PERIOD * 1e3:g} ms, k = B_r pi R^2 H0 L, released at rest from {_PEN_ANGLE:g} deg, '
                     f'time_step {_MAG_STEP:g} s for {_PEN_DURATION:g} s: the least-squares stiffness -sum T theta / '
                     f'sum theta^2 against k ({_PEN_STIFFNESS_TOLERANCE:g}), the zero-crossing period against 2 pi '
                     f'sqrt(J / k) ({_PEN_PERIOD_TOLERANCE:g}) and against the backward-Euler period 2 pi dt / '
                     f'atan(sqrt(k_measured / J) dt) ({_PEN_DISCRETE_TOLERANCE:g}), energy_balance_error relative '
                     f'{_ENERGY_TOLERANCE:g}.'),
        specs=lambda: {'run': _pendulum_spec()}, check=_check_pendulum, heavy=True),
    SelfTestCase(
        name='magnetic_transient_synchronous_rotor',
        label='Magnetic fields transient: magnet rotor locked to a rotating field under load (dynamic moving band)',
        description=(f'magnetic_fields_transient, the magnet rotor of magnetic_transient_rotor_pendulum in a field of '
                     f'{_MAG_FIELD:g} A/m rotating at {_SYNC_FREQUENCY:g} Hz (H_x on the y faces at phase 90 deg, '
                     'H_y on the x faces at phase 0), J = k / (4 omega_s)^2, damping b = k / (4 omega_s), load '
                     'torque k / 4, started at the synchronous speed and the expected load angle, '
                     f'{_SYNC_PERIODS} field periods: over the last one the mean speed against omega_s '
                     f'({_SYNC_SPEED_TOLERANCE:g}), sin of the mean load angle against (T_L + b omega_s) / k = 1/2 '
                     f'({_SYNC_ANGLE_TOLERANCE:g}), the summed backward-Euler equation of motion '
                     f'({_SYNC_MOTION_TOLERANCE:g} of k x span) and energy_balance_error relative '
                     f'{_ENERGY_TOLERANCE:g}.'),
        specs=lambda: {'run': _synchronous_spec()}, check=_check_synchronous, heavy=True),
)
