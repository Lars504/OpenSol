"""Self-tests of the linear structural dynamics of the FEM solids (time_integration newmark / generalized_alpha;
structural_dynamics.py; definition / definition3d register them), each against a closed form or the eigenfrequency
study of the same mesh: a step-loaded bar (d'Alembert: front arrival and impedance velocity), a released cantilever's
free-vibration period (the first eigenfrequency with the average-acceleration period elongation; 2D and 3D) and
Rayleigh decay (zeta = alpha / (2 w) + beta w / 2), and the energy balance of a kicked cantilever (newmark conserves
it, with damping E + D, generalized_alpha only loses)."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_PHYSICS = 'solid'
_TYPE_2D = 'solid_mechanics'        # = definition.SOLID_TYPE_NAME (selftests import no definition)
_TYPE_3D = 'solid_mechanics_3d'     # = definition3d.SOLID_3D_TYPE_NAME
_EIGEN_STUDY = 'eigenfrequency'     # = definition_common.EIGENFREQUENCY_STUDY
_TABLE = 'modes'
_FREQUENCY_COLUMN = 1               # frequency [Hz] in the resonance_table rows
_POINT = 'tip'
_STEEL = (200e9, 0.3, 7850.0)       # E [Pa], nu, rho [kg/m^3]
_ENERGY_NAMES = ('kinetic_energy', 'strain_energy', 'mechanical_energy', 'dissipated_energy')


def _material(selection=('all',)):
    youngs, poisson, density = _STEEL
    return [MaterialSpec('steel', properties={'youngs_modulus': youngs, 'poisson_ratio': poisson, 'rho': density},
                         selection=list(selection))]


def _steel32():
    return tuple(float32_value(value) for value in _STEEL)


def _spec_2d(title, size, settings, features, cell, study, point, derived=()):
    """One solid_mechanics model (plane strain, P2) on a uniform triangle mesh, cpu backend."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]),
        geometry=[GeometrySpec(_POINT, 'point', {'x': point[0], 'y': point[1]})], materials=_material(),
        physics=[PhysicsSpec(_PHYSICS, _TYPE_2D, settings={'discretization': 'quadratic', **settings},
                             features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=cell)],
        solver_defaults=cpu_defaults(), study=study, derived_values=list(derived))


def _spec_3d(title, size, settings, features, cell, study, point):
    """One solid_mechanics_3d model (P2) on a uniform builtin tetrahedron mesh, cpu backend."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2]),
        geometry=[GeometrySpec(_POINT, 'point', {'x': point[0], 'y': point[1], 'z': point[2]})],
        materials=_material(),
        physics=[PhysicsSpec(_PHYSICS, _TYPE_3D, settings={'discretization': 'quadratic', **settings},
                             features=list(features))],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=study)


def _transient(duration):
    return StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration})


def _probe(component):
    return FeatureSpec(f'{component}_p', 'solid_probe', [_POINT], {'component': component})


def _series(results, component) -> tuple:
    series = results.result(_PHYSICS, f'{component}_p')
    return np.asarray(series['t'], dtype=np.float64), np.asarray(series['values'], dtype=np.float64)


def _energy_values():
    return [DerivedValueSpec(name, f'{_PHYSICS}_{name}', [], GLOBAL_DERIVED_OPERATION) for name in _ENERGY_NAMES]


def _energies(results) -> dict:
    derived = results.summary()['derived']
    return {name: float(derived[name]) for name in _ENERGY_NAMES}   # float() also reads 'nan'


def _first_frequency(results) -> float:
    """The lowest resonance_table frequency [Hz] of an eigenfrequency run."""
    rows = results.result(_PHYSICS, _TABLE)['rows']
    if not rows:
        raise ValueError('the eigenfrequency run found no mode')
    return float(rows[0][_FREQUENCY_COLUMN])


def newmark_period_ratio(omega, dt) -> float:
    """Discrete / exact period of an undamped mode under average acceleration: (w dt / 2) / atan(w dt / 2)."""
    half = 0.5 * omega * dt
    return half / math.atan(half)


def upward_crossings(times, values) -> np.ndarray:
    """Times where values cross 0 upwards (linear interpolation between samples)."""
    crossings = []
    for index in range(1, len(values)):
        before, after = values[index - 1], values[index]
        if before < 0.0 <= after and after > before:
            crossings.append(times[index - 1] + (times[index] - times[index - 1]) * (-before) / (after - before))
    return np.asarray(crossings)


def positive_peaks(times, values) -> np.ndarray:
    """(n, 2) [time, value] of the maximum of every complete positive lobe (parabola through the top sample and its
    neighbours)."""
    peaks = []
    positive = values > 0.0
    count = len(values)
    index = 0
    while index < count:
        if not positive[index]:
            index += 1
            continue
        end = index
        while end < count and positive[end]:
            end += 1
        if index > 0 and end < count:   # a lobe cut by the first or last sample is incomplete
            top = index + int(np.argmax(values[index:end]))
            low, mid, high = values[top - 1], values[top], values[top + 1]
            curvature = low - 2.0 * mid + high
            shift = 0.5 * (low - high) / curvature if curvature < 0.0 else 0.0
            step = 0.5 * (times[top + 1] - times[top - 1])
            peaks.append((times[top] + shift * step, mid - 0.25 * (low - high) * shift))
        index = end
    return np.asarray(peaks).reshape(-1, 2)


# ---- dynamics_bar_wave: a plane-strain steel bar 10 x 1 mm, roller on x_lo, rollers on y_lo / y_hi (a 1D P-wave bar,
# modulus M = lambda + 2 mu), a constant traction sigma_0 = 100 MPa on x_hi from t = 0, P2 h 0.25 mm, dt 20 ns (~85
# steps per L / c). d'Alembert at the mid-bar probe: v_x = 0 until the front arrives at L / (2 c), sigma_0 / (rho c)
# until the fixed-end reflection returns at 1.5 L / c, then 0 until the free end's reflection is back at 2.5 L / c.
# Checks: the half-amplitude arrival within 3 % of L / c, the plateau mean over [0.9, 1.3] L / c within 3 % and the
# mean over [1.8, 2.3] L / c within 5 % of sigma_0 / (rho c); newmark and generalized_alpha (rho_infinity 0.8).
_BAR = (10e-3, 1e-3)
_BAR_CELL = 0.25e-3
_BAR_STRESS = 100e6
_BAR_STEP = 2e-8
_BAR_TRANSITS = 2.4
_BAR_ARRIVAL_TOLERANCE = 3e-2
_BAR_PLATEAU = (0.9, 1.3)
_BAR_PLATEAU_TOLERANCE = 3e-2
_BAR_REFLECTED = (1.8, 2.3)
_BAR_REFLECTED_TOLERANCE = 5e-2


def _p_wave():
    """(modulus M, speed c) of the 1D-strain bar."""
    youngs, poisson, density = _steel32()
    modulus = youngs * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    return modulus, math.sqrt(modulus / density)


def _bar_specs():
    _, speed = _p_wave()
    duration = _BAR_TRANSITS * _BAR[0] / speed
    features = [FeatureSpec('anchor', 'roller', ['x_lo']), FeatureSpec('sides', 'roller', ['y_lo', 'y_hi']),
                FeatureSpec('step', 'boundary_load', ['x_hi'], {'t_x': _BAR_STRESS, 't_y': 0.0}), _probe('v_x')]
    return {scheme: _spec_2d(f"step-loaded bar, d'Alembert wave ({scheme})", _BAR,
                             {'time_integration': scheme, 'time_step': _BAR_STEP, 'rho_infinity': 0.8}, features,
                             _BAR_CELL, _transient(duration), (0.5 * _BAR[0], 0.5 * _BAR[1]))
            for scheme in ('newmark', 'generalized_alpha')}


def _window_mean(times, values, window, transit):
    inside = (times >= window[0] * transit) & (times <= window[1] * transit)
    return float(values[inside].mean()) if inside.any() else math.nan


def _check_bar(results_by_name):
    density = _steel32()[2]
    _, speed = _p_wave()
    transit = _BAR[0] / speed
    velocity = _BAR_STRESS / (density * speed)
    errors, tolerances, details = {}, {}, {}
    for scheme, results in results_by_name.items():
        times, values = _series(results, 'v_x')
        arrived = np.flatnonzero(values >= 0.5 * velocity)
        if not arrived.size:
            errors[f'{scheme} arrival'], tolerances[f'{scheme} arrival'] = math.inf, 1.0
            continue
        first = int(arrived[0])
        arrival = times[first]
        if first > 0:   # interpolate the half-amplitude crossing
            before, after = values[first - 1], values[first]
            fraction = (0.5 * velocity - before) / (after - before)
            arrival = times[first - 1] + (times[first] - times[first - 1]) * fraction
        errors[f'{scheme} arrival'] = abs(arrival - 0.5 * transit) / transit
        tolerances[f'{scheme} arrival'] = _BAR_ARRIVAL_TOLERANCE
        plateau = _window_mean(times, values, _BAR_PLATEAU, transit)
        reflected = _window_mean(times, values, _BAR_REFLECTED, transit)
        errors[f'{scheme} plateau'] = abs(plateau / velocity - 1.0)
        tolerances[f'{scheme} plateau'] = _BAR_PLATEAU_TOLERANCE
        errors[f'{scheme} after reflection'] = abs(reflected) / velocity
        tolerances[f'{scheme} after reflection'] = _BAR_REFLECTED_TOLERANCE
        details[scheme] = {'arrival': arrival, 'expected_arrival': 0.5 * transit, 'plateau': plateau,
                           'expected_plateau': velocity, 'after_reflection': reflected}
    return scaled_worst_result(errors, tolerances, **details)


# ---- cantilevers: steel, fixed on x_lo, a tip traction on x_hi released at t = 0+ (initial_state
# static_equilibrium, value P max(0, 1 - t / 1 ps): P at the start, 0 from the first step), P2 h 0.5 mm, dt ~ T1 / 40
# of the Euler-Bernoulli estimate. The reference is the first eigenfrequency of the same mesh (target 0); the tip
# probe's mean upward zero-crossing period must match T1 x (w dt / 2) / atan(w dt / 2) (average acceleration) within
# 0.5 %. The second mode holds ~ 3 % of the static tip deflection (its crossings shift the mean over 3 periods by
# ~ 0.1 %).
_RELEASE = 'max(0, 1 - t/1e-12)'
_CANTILEVER_2D = (10e-3, 1e-3)
_CANTILEVER_3D = (10e-3, 1e-3, 0.5e-3)   # bending about y (thickness 0.5 mm along z) is the first mode
_CANTILEVER_CELL = 0.5e-3
_CANTILEVER_TRACTION = 1e6
_STEPS_PER_PERIOD = 40
_PERIODS = 4.2               # 4 upward crossings, 3 complete positive lobes after the first
_PERIOD_TOLERANCE = 5e-3
# Rayleigh run: alpha = 2 zeta w_est, beta = 2 zeta / w_est (zeta_est = 0.01 + 0.01 at w_est). The measured damping
# ratio from the log decrement of the positive tip peaks after the first (the second mode, zeta_2 ~ 0.06, has died out)
# against alpha / (2 w1) + beta w1 / 2 of the eigenfrequency run's w1, within 5 %.
_ZETA_PART = 0.01
_ZETA_TOLERANCE = 5e-2


def _bending_frequency(length, thickness, modulus, density) -> float:
    """First Euler-Bernoulli cantilever frequency [Hz]."""
    return 1.8751 ** 2 / (2.0 * math.pi) * math.sqrt(modulus * thickness ** 2 / (12.0 * density)) / length ** 2


def _estimate_2d() -> float:
    youngs, poisson, density = _STEEL
    return _bending_frequency(_CANTILEVER_2D[0], _CANTILEVER_2D[1], youngs / (1.0 - poisson ** 2), density)


def _estimate_3d() -> float:
    youngs, _, density = _STEEL
    return _bending_frequency(_CANTILEVER_3D[0], _CANTILEVER_3D[2], youngs, density)


def _rayleigh(frequency) -> dict:
    omega = 2.0 * math.pi * frequency
    return {'rayleigh_alpha': 2.0 * _ZETA_PART * omega, 'rayleigh_beta': 2.0 * _ZETA_PART / omega}


def _dynamic_settings(frequency, extra=None) -> dict:
    return {'time_integration': 'newmark', 'time_step': 1.0 / (_STEPS_PER_PERIOD * frequency),
            'initial_state': 'static_equilibrium', **(extra or {})}


def _cantilever_2d_specs():
    frequency = _estimate_2d()
    length, height = _CANTILEVER_2D
    point = (length, 0.5 * height)
    load = FeatureSpec('strike', 'boundary_load', ['x_hi'], {'t_x': 0.0,
                                                              't_y': f'{-_CANTILEVER_TRACTION!r}*{_RELEASE}'})
    clamp = FeatureSpec('clamp', 'fixed', ['x_lo'])
    duration = _PERIODS / frequency
    return {
        'modes': _spec_2d('cantilever modes (2D)', _CANTILEVER_2D, {'target_frequency': 0.0},
                          [clamp, FeatureSpec(_TABLE, 'resonance_table')], _CANTILEVER_CELL,
                          StudySpec(type=_EIGEN_STUDY, settings={'n_resonances': 2}), point),
        'free': _spec_2d('released cantilever, free vibration (2D, newmark)', _CANTILEVER_2D,
                         _dynamic_settings(frequency), [clamp, load, _probe('u_y')], _CANTILEVER_CELL,
                         _transient(duration), point),
        'damped': _spec_2d('released cantilever, Rayleigh damping (2D, newmark)', _CANTILEVER_2D,
                           _dynamic_settings(frequency, _rayleigh(frequency)), [clamp, load, _probe('u_y')],
                           _CANTILEVER_CELL, _transient(duration), point)}


def _cantilever_3d_specs():
    frequency = _estimate_3d()
    length, width, height = _CANTILEVER_3D
    point = (length, 0.5 * width, 0.5 * height)
    load = FeatureSpec('strike', 'boundary_load', ['x_hi'], {'t_x': 0.0, 't_y': 0.0,
                                                              't_z': f'{-_CANTILEVER_TRACTION!r}*{_RELEASE}'})
    clamp = FeatureSpec('clamp', 'fixed', ['x_lo'])
    return {
        'modes': _spec_3d('cantilever modes (3D)', _CANTILEVER_3D, {'target_frequency': 0.0},
                          [clamp, FeatureSpec(_TABLE, 'resonance_table')], _CANTILEVER_CELL,
                          StudySpec(type=_EIGEN_STUDY, settings={'n_resonances': 2}), point),
        'free': _spec_3d('released cantilever, free vibration (3D, newmark)', _CANTILEVER_3D,
                         _dynamic_settings(frequency), [clamp, load, _probe('u_z')], _CANTILEVER_CELL,
                         _transient(_PERIODS / frequency), point)}


def _period_items(results, component, frequency, dt, errors, tolerances, details):
    """'free period': the mean upward zero-crossing period of the tip against the Newmark period of mode 1."""
    times, values = _series(results, component)
    crossings = upward_crossings(times, values)
    if crossings.size < 3:
        errors['free period'], tolerances['free period'] = math.inf, 1.0
        details['crossings'] = crossings.tolist()
        return
    measured = float(crossings[-1] - crossings[0]) / (crossings.size - 1)
    omega = 2.0 * math.pi * frequency
    expected = newmark_period_ratio(omega, dt) / frequency
    errors['free period'] = abs(measured / expected - 1.0)
    tolerances['free period'] = _PERIOD_TOLERANCE
    details.update(period=measured, expected_period=expected, first_frequency=frequency)


def _check_cantilever_2d(results_by_name):
    frequency = _first_frequency(results_by_name['modes'])
    estimate = _estimate_2d()
    dt = 1.0 / (_STEPS_PER_PERIOD * estimate)
    errors, tolerances, details = {}, {}, {}
    _period_items(results_by_name['free'], 'u_y', frequency, dt, errors, tolerances, details)
    times, values = _series(results_by_name['damped'], 'u_y')
    peaks = positive_peaks(times, values)[1:]   # the first lobe still carries the second mode
    rayleigh = _rayleigh(estimate)
    omega = 2.0 * math.pi * frequency
    expected = rayleigh['rayleigh_alpha'] / (2.0 * omega) + rayleigh['rayleigh_beta'] * omega / 2.0
    if peaks.shape[0] < 3 or np.any(peaks[:, 1] <= 0.0):
        errors['damping ratio'], tolerances['damping ratio'] = math.inf, 1.0
    else:
        decrement = math.log(peaks[0, 1] / peaks[-1, 1]) / (peaks.shape[0] - 1)
        measured = decrement / math.sqrt(4.0 * math.pi ** 2 + decrement ** 2)
        errors['damping ratio'] = abs(measured / expected - 1.0)
        tolerances['damping ratio'] = _ZETA_TOLERANCE
        details.update(damping_ratio=measured, expected_damping_ratio=expected)
    details['peaks'] = peaks.tolist()
    return scaled_worst_result(errors, tolerances, **details)


def _check_cantilever_3d(results_by_name):
    frequency = _first_frequency(results_by_name['modes'])
    dt = 1.0 / (_STEPS_PER_PERIOD * _estimate_3d())
    errors, tolerances, details = {}, {}, {}
    _period_items(results_by_name['free'], 'u_z', frequency, dt, errors, tolerances, details)
    return scaled_worst_result(errors, tolerances, **details)


# ---- dynamics_energy: the 2D cantilever kicked from rest with v_y = V (x / L)^2 (initial_values; P2 holds it exactly
# and the consistent mass integrates it exactly: E0 = 1/2 rho V^2 L H / 5 per m of depth, the clamp at rest), 2 periods.
# newmark undamped: mechanical_energy = E0 within 1e-6 and dissipated_energy 0; newmark with the Rayleigh damping above:
# mechanical + dissipated = E0 within 1e-6 (the midpoint dissipation is the scheme's exact balance) and the mechanical
# energy below 0.95 E0; generalized_alpha (rho_infinity 0.5): below E0 (numerical damping only removes energy) and above
# 0.5 E0 (the low modes that carry it are barely damped).
_KICK = 1.0
_ENERGY_TOLERANCE = 1e-6
_ENERGY_PERIODS = 2.0


def _energy_specs():
    frequency = _estimate_2d()
    length, height = _CANTILEVER_2D
    kick = FeatureSpec('kick', 'initial_values', ['all'], {'v_y': f'{_KICK!r}*(x/{length!r})*(x/{length!r})'})
    features = [FeatureSpec('clamp', 'fixed', ['x_lo']), kick, _probe('u_y')]
    base = {'time_integration': 'newmark', 'time_step': 1.0 / (_STEPS_PER_PERIOD * frequency)}
    runs = {'newmark': base, 'damped': {**base, **_rayleigh(frequency)},
            'generalized_alpha': {**base, 'time_integration': 'generalized_alpha', 'rho_infinity': 0.5}}
    return {run: _spec_2d(f'kicked cantilever energy balance ({run})', _CANTILEVER_2D, settings, features,
                          _CANTILEVER_CELL, _transient(_ENERGY_PERIODS / frequency), (length, 0.5 * height),
                          derived=_energy_values())
            for run, settings in runs.items()}


def _check_energy(results_by_name):
    _, _, density = _steel32()
    length, height = _CANTILEVER_2D
    initial = 0.5 * density * _KICK ** 2 * length * height / 5.0
    energies = {run: _energies(results) for run, results in results_by_name.items()}
    plain, damped, alpha = energies['newmark'], energies['damped'], energies['generalized_alpha']
    errors = {'newmark conserved': abs(plain['mechanical_energy'] / initial - 1.0),
              'newmark dissipated': abs(plain['dissipated_energy']) / initial,
              'damped balance': abs((damped['mechanical_energy'] + damped['dissipated_energy']) / initial - 1.0),
              'damped decays': max(damped['mechanical_energy'] / initial - 0.95, 0.0),
              'generalized_alpha loses': max(alpha['mechanical_energy'] / initial - 1.0, 0.0),
              'generalized_alpha keeps': max(0.5 - alpha['mechanical_energy'] / initial, 0.0)}
    tolerances = {'newmark conserved': _ENERGY_TOLERANCE, 'newmark dissipated': _ENERGY_TOLERANCE,
                  'damped balance': _ENERGY_TOLERANCE, 'damped decays': _ENERGY_TOLERANCE,
                  'generalized_alpha loses': _ENERGY_TOLERANCE, 'generalized_alpha keeps': _ENERGY_TOLERANCE}
    if any(math.isnan(value) for run in energies.values() for value in run.values()):
        errors['energies read'], tolerances['energies read'] = math.inf, 1.0
    return scaled_worst_result(errors, tolerances, initial_energy=initial, energies=energies)


DYNAMICS_CASES_2D = (
    SelfTestCase(
        name='dynamics_bar_wave',
        label="Structural dynamics: d'Alembert wave in a step-loaded bar (newmark, generalized-alpha)",
        description=("A 10 x 1 mm plane-strain bar on rollers with a 100 MPa step traction on x_hi (P2, dt 20 ns): the "
                     'mid-bar velocity front arrives at L / (2 c) (3 % of L / c), its plateau is sigma / (rho c) (3 %) '
                     'and the fixed-end reflection brings it back to 0 (5 %). measured = error in tolerance units, '
                     'tolerance 1.'),
        specs=_bar_specs, check=_check_bar),
    SelfTestCase(
        name='dynamics_cantilever_2d',
        label='Structural dynamics: released cantilever period and Rayleigh decay (2D)',
        description=('A 10 x 1 mm plane-strain steel cantilever released from a static tip load (newmark, ~40 steps '
                     'per period): the free-vibration period against the first eigenfrequency of the same mesh with '
                     'the average-acceleration period elongation (0.5 %), and with Rayleigh damping the log-decrement '
                     'damping ratio against alpha / (2 w) + beta w / 2 (5 %). measured = error in tolerance units, '
                     'tolerance 1.'),
        specs=_cantilever_2d_specs, check=_check_cantilever_2d),
    SelfTestCase(
        name='dynamics_energy',
        label='Structural dynamics: energy balance of a kicked cantilever',
        description=('The 2D cantilever kicked with v_y = V (x / L)^2: newmark keeps the mechanical energy 1/2 rho V^2 '
                     'L H / 5 (1e-6), with Rayleigh damping mechanical + dissipated energy (1e-6), generalized_alpha '
                     'only loses energy. measured = error in tolerance units, tolerance 1.'),
        specs=_energy_specs, check=_check_energy),
)

DYNAMICS_CASES_3D = (
    SelfTestCase(
        name='dynamics_cantilever_3d',
        label='Structural dynamics: released cantilever period (3D tetrahedra)',
        description=('A 10 x 1 x 0.5 mm steel cantilever (P2 tetrahedra) released from a static tip load (newmark, ~40 '
                     'steps per period): the free-vibration period against the first eigenfrequency of the same mesh '
                     'with the average-acceleration period elongation (0.5 %). measured = error in tolerance units, '
                     'tolerance 1.'),
        specs=_cantilever_3d_specs, check=_check_cantilever_3d),
)
