"""Self-tests of the membrane time domain and of the viscous / stretching extensions against closed forms: the plucked
1D string (Newmark period and energy conservation), its Rayleigh-damped decay (logarithmic decrement) and damped
eigenfrequency (quadratic eigenproblem Q), the Kirchhoff-Carrier string (Duffing columns of the resonance table, the
period of the nonlinear free vibration against the elliptic-integral period, and its steady states under a pressure
against the cubic equation of one harmonic), and a guide driven by a time-domain
port between absorbing rings (reflected modal power, work rate = twice the incident power)."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import (EIGENFREQUENCY_STUDY, GLOBAL_DERIVED_OPERATION, NONLINEAR_VIBRATION_STUDY,
                             TIME_DEPENDENT_STUDY, SelfTestCase)
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           ParameterSpec, PhysicsSpec, StudySpec)

_PHYSICS = 'membrane'
_MEMBRANE_TYPE = 'membrane'   # = definition.MEMBRANE_TYPE_NAME (selftests never import the definition)
_TABLE = 'modes'
_PROBE = 'middle_probe'
_TENSION = float32_value(50.0)              # N/m (as selftests._FILM)
_AREAL_DENSITY = float32_value(1.55e-4)     # kg/m^2
_FILM = {'tension': _TENSION, 'areal_density': _AREAL_DENSITY}
_ENERGY_NAMES = ('kinetic_energy', 'strain_energy', 'total_energy', 'work_done', 'dissipated_energy')

# ---- the plucked string: L = 1 mm, 200 P2 cells, clamped ends, w0 = A sin(pi x / L) (mode 1 to (k h)^4 ~ 1e-8) ----
_LENGTH = 1.0e-3
_CELLS = 200
_MESH_LENGTH = _CELLS * float32_value(_LENGTH / _CELLS)
_AMPLITUDE = 1e-9                  # m (linear runs)
_PERIODS = 3.0
_NEWMARK_STEPS_PER_PERIOD = 40     # newmark run: discrete period pi dt / atan(omega dt / 2) checked exactly
_DAMPED_STEPS_PER_PERIOD = 80      # damped run, the scheme fitted to mode 1: the period is exact, the decay slow by
_FITTED_WAVE_TOLERANCE = 1e-3      # (omega dt)^2 / 6 ~ 1e-3 of zeta omega t ~ 0.25 (of A; the plain step: 1.3e-2)
_ZETA = 1e-2                       # mass-proportional damping ratio of mode 1 in the decay run
_WAVE_TOLERANCE = 1e-5             # of A: probe vs A cos(omega_dt t)
_ENERGY_TOLERANCE = 1e-5           # relative: total energy vs T A^2 pi^2 / (4 L) (P2 interpolant of the sine)
_CONSERVATION_TOLERANCE = 1e-9     # relative: newmark dissipated energy without damping
_DECREMENT_TOLERANCE = 1e-2        # relative logarithmic decrement
# damped eigenfrequency: rayleigh alpha and beta together, c = alpha + beta omega0^2 = 2 zeta_e omega0
_EIGEN_ALPHA_ZETA, _EIGEN_BETA_ZETA = 3e-3, 2e-3
_EIGEN_TOLERANCE = 1e-6
# Kirchhoff-Carrier: stretching stiffness C (E A / width); kappa A^2 = 1e-2 at the nonlinear amplitude
_STRETCHING = float32_value(1e4)   # N/m
_POISSON = 0.23
_DUFFING_TOLERANCE = 1e-5          # modal mass, k3, kappa against the closed forms
# clamped square film, mode 1 (sin sin) at 1 m peak: k3 L^2 / (E h) at nu = 0.23 with the in-plane displacement relaxed
# (two independent solutions of the in-plane problem, a sine series and bilinear elements)
_SQUARE_K3, _SQUARE_TOLERANCE = 10.987, 1e-3
_STRETCHING_LOSS, _MOBILITY = float32_value(1e-4), 1e-6   # of the resonance-table models alone
_SQUARE_SIDE, _SQUARE_CELLS = 1.0e-4, 8
_NONLINEAR_SHIFT = 1e-2            # kappa A^2 of the nonlinear run
_NONLINEAR_STEPS_PER_PERIOD = 400
_NONLINEAR_PERIOD_TOLERANCE = 2e-4   # relative period (the shift itself is ~1e-2)


def _wave_speed():
    return math.sqrt(_TENSION / _AREAL_DENSITY)


def _omega0():
    """Angular frequency of mode 1 of the clamped string [rad/s]."""
    return math.pi * _wave_speed() / _MESH_LENGTH


def _sine(amplitude) -> str:
    return f'{amplitude!r}*sin(pi*x/{_MESH_LENGTH!r})'


def _energy_values():
    return [DerivedValueSpec(name, f'{_PHYSICS}_{name}', [], GLOBAL_DERIVED_OPERATION) for name in _ENERGY_NAMES]


def _energies(results) -> dict:
    derived = results.summary()['derived']
    return {name: float(derived[name]) for name in _ENERGY_NAMES}


def _string(title, material, settings, study, features=(), derived=()):
    features = [FeatureSpec('ends', 'clamped', ['x_lo', 'x_hi']), *features]
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=_LENGTH, size_y=None),
        geometry=[GeometrySpec('middle', 'point', {'x': 0.5 * _LENGTH, 'y': 0.0})],
        materials=[MaterialSpec('film', properties=material, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE, settings=settings, features=features)],
        meshes=[MeshSpec(mode='uniform', dx=_LENGTH / _CELLS)], solver_defaults=cpu_defaults(), study=study,
        derived_values=list(derived))


def _plucked(title, material, amplitude, steps_per_period, periods=_PERIODS, **settings):
    dt = 2.0 * math.pi / (_omega0() * steps_per_period)
    settings = {'time_integration': 'newmark', 'time_step': dt, 'initial_state': 'initial_values', **settings}
    features = [FeatureSpec('pluck', 'initial_values', ['all'], {'w': _sine(amplitude)}),
                FeatureSpec(_PROBE, 'field_probe', ['middle']), FeatureSpec('energy', 'energy_monitor')]
    study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': periods * steps_per_period * dt})
    return _string(title, material, settings, study, features, _energy_values())


def _probe_series(results) -> tuple:
    result = results.result(_PHYSICS, _PROBE)
    return np.asarray(result['x'], dtype=np.float64), np.asarray(result['series']['w'], dtype=np.float64)


def _downward_crossings(times, values) -> np.ndarray:
    """Linearly interpolated times where values cross zero downwards."""
    index = np.flatnonzero((values[:-1] > 0.0) & (values[1:] <= 0.0))
    fraction = values[index] / (values[index] - values[index + 1])
    return times[index] + fraction * (times[index + 1] - times[index])


def _crossing_period(times, values):
    crossings = _downward_crossings(times, values)
    if crossings.size < 2:
        return math.nan
    return float(crossings[-1] - crossings[0]) / (crossings.size - 1)


def _peaks(times, values) -> np.ndarray:
    """Parabola-refined local maxima values."""
    index = np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])) + 1
    left, middle, right = values[index - 1], values[index], values[index + 1]
    curvature = left - 2.0 * middle + right
    offset = np.where(curvature != 0.0, 0.5 * (left - right) / np.where(curvature != 0.0, curvature, 1.0), 0.0)
    return middle - 0.25 * (left - right) * offset


# ---- membrane_string_time_domain: free vibration (newmark), Rayleigh decay, damped eigenfrequency ----
def _string_specs():
    alpha = float32_value(2.0 * _ZETA * _omega0())
    omega = _omega0()
    eigen_material = {**_FILM, 'rayleigh_alpha': float32_value(2.0 * _EIGEN_ALPHA_ZETA * omega),
                      'rayleigh_beta': float32_value(2.0 * _EIGEN_BETA_ZETA / omega)}
    modes = _string('Rayleigh-damped string modes', eigen_material, {'target_frequency': omega / (2.0 * math.pi)},
                    StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
                    [FeatureSpec(_TABLE, 'resonance_table')])
    return {'free': _plucked('plucked string (newmark)', dict(_FILM), _AMPLITUDE, _NEWMARK_STEPS_PER_PERIOD),
            'damped': _plucked('plucked Rayleigh-damped string', {**_FILM, 'rayleigh_alpha': alpha}, _AMPLITUDE,
                               _DAMPED_STEPS_PER_PERIOD, periods=4.0, fitted_frequency=omega / (2.0 * math.pi)),
            'modes': modes}


def _check_string(results_by_name):
    omega = _omega0()
    errors, tolerances, details = {}, {}, {}
    # free: probe vs A cos(omega_dt t) with the Newmark discrete frequency; energy E0 conserved
    times, values = _probe_series(results_by_name['free'])
    dt = 2.0 * math.pi / (omega * _NEWMARK_STEPS_PER_PERIOD)
    discrete = (2.0 / dt) * math.atan(0.5 * omega * dt)
    expected = _AMPLITUDE * np.cos(discrete * times)
    errors['free wave'] = float(np.max(np.abs(values - expected))) / _AMPLITUDE if times.size else math.inf
    tolerances['free wave'] = _WAVE_TOLERANCE
    energy0 = _TENSION * _AMPLITUDE ** 2 * math.pi ** 2 / (4.0 * _MESH_LENGTH)   # per m of width
    energies = _energies(results_by_name['free'])
    errors['free energy'] = abs(energies['total_energy'] / energy0 - 1.0)
    errors['free conservation'] = abs(energies['dissipated_energy']) / energy0
    tolerances.update({'free energy': _ENERGY_TOLERANCE, 'free conservation': _CONSERVATION_TOLERANCE})
    # damped: logarithmic decrement of the probe maxima against 2 pi zeta / sqrt(1 - zeta^2)
    times, values = _probe_series(results_by_name['damped'])
    decay, ringing = _ZETA * omega, omega * math.sqrt(1.0 - _ZETA ** 2)
    expected = _AMPLITUDE * np.exp(-decay * times) * (np.cos(ringing * times) + decay / ringing * np.sin(ringing * times))
    errors['fitted damped wave'] = float(np.max(np.abs(values - expected))) / _AMPLITUDE if times.size else math.inf
    tolerances['fitted damped wave'] = _FITTED_WAVE_TOLERANCE
    peaks = _peaks(times, values)
    if peaks.size >= 3:
        measured = math.log(peaks[0] / peaks[-1]) / (peaks.size - 1)
        expected_decrement = 2.0 * math.pi * _ZETA / math.sqrt(1.0 - _ZETA ** 2)
        errors['decrement'] = abs(measured / expected_decrement - 1.0)
        details.update(decrement=measured, expected_decrement=expected_decrement)
    else:
        errors['decrement'] = math.inf
    tolerances['decrement'] = _DECREMENT_TOLERANCE
    damped = _energies(results_by_name['damped'])
    errors['damped balance'] = abs(damped['total_energy'] + damped['dissipated_energy'] - energy0) / energy0
    tolerances['damped balance'] = _ENERGY_TOLERANCE
    # modes: s^2 + c s + omega0^2 = 0, c = alpha + beta omega0^2: omega = sqrt(omega0^2 - c^2 / 4) + j c / 2
    row = results_by_name['modes'].result(_PHYSICS, _TABLE)['rows'][0]
    c = 2.0 * (_EIGEN_ALPHA_ZETA + _EIGEN_BETA_ZETA) * omega
    real = math.sqrt(omega ** 2 - 0.25 * c * c)
    errors['eigen frequency'] = abs(float(row[1]) / (real / (2.0 * math.pi)) - 1.0)
    errors['eigen q'] = abs(float(row[3]) / (real / c) - 1.0)
    tolerances.update({'eigen frequency': _EIGEN_TOLERANCE, 'eigen q': 10.0 * _EIGEN_TOLERANCE})
    details.update(energy0=energy0, free_energies=energies, damped_energies=damped, eigen_row=[float(v) for v in row])
    return scaled_worst_result(errors, tolerances, **details)


# ---- membrane_string_duffing: Kirchhoff-Carrier string: resonance-table Duffing columns and the nonlinear period ----
def _duffing_closed_form() -> dict:
    """Mode 1 at 1 m peak, per m of width: m = rho_s L / 2, k = omega0^2 m, k3 = C pi^4 / (8 L^3), kappa = 3 k3 / (8 k)
    (= 3 C pi^2 / (32 T L^2))."""
    mass = 0.5 * _AREAL_DENSITY * _MESH_LENGTH
    stiffness = _omega0() ** 2 * mass
    k3 = _STRETCHING * math.pi ** 4 / (8.0 * _MESH_LENGTH ** 3)
    return {'modal_mass': mass, 'duffing_k3': k3, 'amplitude_frequency_coefficient': 3.0 * k3 / (8.0 * stiffness),
            'stiffness': stiffness}


def _nonlinear_amplitude() -> float:
    return math.sqrt(_NONLINEAR_SHIFT / _duffing_closed_form()['amplitude_frequency_coefficient'])


def _duffing_specs():
    material = {**_FILM, 'sheet_youngs_modulus': _STRETCHING * (1.0 - _POISSON ** 2), 'plate_poisson_ratio': _POISSON}
    lossy = {**material, 'stretching_loss_factor': _STRETCHING_LOSS}
    modes = _string('Kirchhoff-Carrier string modes', lossy, {'target_frequency': _omega0() / (2.0 * math.pi)},
                    StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
                    [FeatureSpec(_TABLE, 'resonance_table')])
    square = ModelSpec(
        title='Self-test: stretching of a clamped square film (half model)',
        domain=DomainSpec(size_x=0.5 * _SQUARE_SIDE, size_y=_SQUARE_SIDE),
        materials=[MaterialSpec('film', properties=material, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE,
                             settings={'target_frequency': _wave_speed() / (math.sqrt(2.0) * _SQUARE_SIDE)},
                             features=[FeatureSpec('edges', 'clamped', ['y_lo', 'y_hi']),
                                       FeatureSpec('pad', 'clamped', ['x_lo'], {'mobility': _MOBILITY}),
                                       FeatureSpec('mirror', 'symmetry', ['x_hi']),   # the row: the whole film
                                       FeatureSpec(_TABLE, 'resonance_table')])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_SQUARE_SIDE / _SQUARE_CELLS)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}))
    return {'modes': modes, 'square': square, 'free': _plucked('large-amplitude Kirchhoff-Carrier string', material,
                                             _nonlinear_amplitude(), _NONLINEAR_STEPS_PER_PERIOD)}


def _duffing_period(amplitude) -> float:
    """Exact period of m q'' + k q + k3 q^3 = 0 from q(0) = A at rest: 4 K(m_e) / sqrt(omega0^2 + e A^2), e = k3 / m,
    m_e = e A^2 / (2 (omega0^2 + e A^2))."""
    from scipy.special import ellipk
    closed = _duffing_closed_form()
    epsilon = closed['duffing_k3'] / closed['modal_mass']
    squared = _omega0() ** 2 + epsilon * amplitude ** 2
    return 4.0 * float(ellipk(epsilon * amplitude ** 2 / (2.0 * squared))) / math.sqrt(squared)


def _check_duffing(results_by_name):
    table = results_by_name['modes'].result(_PHYSICS, _TABLE)
    closed = _duffing_closed_form()
    errors, tolerances = {}, {}
    row = dict(zip(table['columns'], table['rows'][0]))
    for name in ('modal_mass', 'duffing_k3', 'amplitude_frequency_coefficient'):
        errors[name] = abs(float(row.get(name, math.nan)) / closed[name] - 1.0)
        tolerances[name] = _DUFFING_TOLERANCE
    # one loss factor: 1 / Q = (2 / 3) eta kappa a^2; the kinetic energy sin^2: participation length 2 L / 3
    for name, expected in (('amplitude_loss_coefficient', 2.0 / 3.0 * _STRETCHING_LOSS * closed['amplitude_frequency_coefficient']),
                           ('participation_length', 2.0 / 3.0 * _MESH_LENGTH)):
        errors[name] = abs(float(row.get(name, math.nan)) / expected - 1.0)
        tolerances[name] = _DUFFING_TOLERANCE
    square = results_by_name['square'].result(_PHYSICS, _TABLE)
    k3 = float(dict(zip(square['columns'], square['rows'][0]))['duffing_k3'])
    modulus = _STRETCHING * (1.0 - _POISSON ** 2)
    square_mass = float(dict(zip(square['columns'], square['rows'][0]))['modal_mass'])
    errors['square mass'] = abs(square_mass / (0.25 * _AREAL_DENSITY * _SQUARE_SIDE ** 2) - 1.0)
    tolerances['square mass'] = _SQUARE_TOLERANCE
    errors['square k3'] = abs(k3 * _SQUARE_SIDE ** 2 / (_SQUARE_K3 * modulus) - 1.0)
    tolerances['square k3'] = _SQUARE_TOLERANCE
    # the pad and its mirror image each take mobility F^2 / 2, F = T int dw/dx dy = 2 T at 1 m peak
    square_row = dict(zip(square['columns'], square['rows'][0]))
    omega = math.sqrt(2.0) * math.pi * _wave_speed() / _SQUARE_SIDE
    for name, expected in (('pad_F_z', 2.0 * _TENSION), ('participation_area', 4.0 / 9.0 * _SQUARE_SIDE ** 2),
                           ('total_q_factor', 0.25 * _AREAL_DENSITY * _SQUARE_SIDE ** 2 * omega ** 3
                            / (2.0 * _MOBILITY * (2.0 * _TENSION) ** 2))):
        errors[f'square {name}'] = abs(float(square_row.get(name, math.nan)) / expected - 1.0)
        tolerances[f'square {name}'] = _SQUARE_TOLERANCE
    times, values = _probe_series(results_by_name['free'])
    amplitude = _nonlinear_amplitude()
    dt = 2.0 * math.pi / (_omega0() * _NONLINEAR_STEPS_PER_PERIOD)
    # Newmark lengthens the period by ~ (omega dt)^2 / 12; the exact Duffing period is corrected by that factor
    expected = _duffing_period(amplitude) * (1.0 + (2.0 * math.pi / _NONLINEAR_STEPS_PER_PERIOD) ** 2 / 12.0)
    measured = _crossing_period(times, values)
    errors['nonlinear period'] = abs(measured / expected - 1.0)
    tolerances['nonlinear period'] = _NONLINEAR_PERIOD_TOLERANCE
    energies = _energies(results_by_name['free'])
    errors['nonlinear conservation'] = abs(energies['dissipated_energy']) / energies['total_energy']
    tolerances['nonlinear conservation'] = 1e-4   # Newmark with a nonlinear force: second order, not exact
    linear_period = 2.0 * math.pi / _omega0()
    return scaled_worst_result(errors, tolerances, row=row, closed_form=closed, period=measured,
                               expected_period=expected, linear_period=linear_period, time_step=dt,
                               relative_shift=linear_period / measured - 1.0, energies=energies)


# ---- membrane_string_steady_states: the Kirchhoff-Carrier string under p sin(pi x / L) cos(omega t) with rayleigh_alpha:
# w = Re(a e^{j omega t}) sin(pi x / L) solves the one-harmonic equation exactly, (omega_1^2 - omega^2 + j omega alpha +
# 3/4 e |a|^2) a = s p / rho_s, e = k3 / m: a cubic in |a|^2 with its folds and, for the amplitude a(t), growth rates ----
_STEADY_Q = 50.0
_STEADY_DETUNING = math.sqrt(3.0)          # of omega_1 / Q: twice the smallest with two stable states
_STEADY_LEVELS = (0.0, 0.3, 1.0, 3.0)      # 1 = the geometric mean of the two switching drives, 0 = at rest
_STEADY_TOLERANCE = 4e-5                   # amplitudes, phases, drives: the pressure is constant per cell (1e-5)
_STEADY_GROWTH_TOLERANCE = 1e-4            # of alpha
# a third run at a Q where the linewidth is near the rounding of omega^2: over the frequency, with d the detuning and X the
# shift by the stretching in linewidths, (d - X)^2 + 1/4 = X_p / (4 X): the largest shift X_p and one fold below it
_SHARP_Q = 1e9
_SHARP_SHIFT = 20.0                        # X_p
_SHARP_TOLERANCE = 3e-4                    # measured 5e-5


def _steady_numbers() -> dict:
    """alpha, frequency, its detuning from the damped resonance [linewidths], the cubic's coefficient, the pressure."""
    omega1, closed = _omega0(), _duffing_closed_form()
    alpha = float32_value(omega1 / _STEADY_Q)
    frequency = omega1 * (1.0 + _STEADY_DETUNING / _STEADY_Q) / (2.0 * math.pi)
    cubic = 0.75 * closed['duffing_k3'] / closed['modal_mass']
    damped = math.sqrt(omega1 ** 2 - 0.25 * alpha ** 2)   # omega_1 / Q = alpha: the linewidth
    numbers = {'alpha': alpha, 'frequency': frequency, 'cubic': cubic,
               'detuning': (2.0 * math.pi * frequency - damped) / alpha}
    drives = [drive for _, drive in _steady_folds(numbers)]
    numbers['pressure'] = float32_value(math.sqrt(drives[0] * drives[1]) * _AREAL_DENSITY)
    return numbers


def _steady_linear(numbers, frequency) -> complex:
    omega = 2.0 * math.pi * frequency
    return _omega0() ** 2 - omega ** 2 + 1j * omega * numbers['alpha']


def _steady_folds(numbers) -> list:
    """[(|a|^2, |s p / rho_s|)] where the drive over the amplitude is largest, then smallest."""
    linear, cubic = _steady_linear(numbers, numbers['frequency']), numbers['cubic']
    root = math.sqrt(4.0 * linear.real ** 2 - 3.0 * abs(linear) ** 2)
    squares = [(-2.0 * linear.real - sign * root) / (3.0 * cubic) for sign in (1.0, -1.0)]
    return [(square, abs(linear + cubic * square) * math.sqrt(square)) for square in squares]


def _steady_states(numbers, level, frequency) -> list:
    """[(a, largest growth rate)] of every state in order of size: the roots of the cubic, and the eigenvalues of
    -j T' da/dt = -(T a + F - load) linearised, T' = j alpha - 2 omega."""
    linear, cubic = _steady_linear(numbers, frequency), numbers['cubic']
    drive = level * numbers['pressure'] / _AREAL_DENSITY
    roots = np.roots([cubic ** 2, 2.0 * cubic * linear.real, abs(linear) ** 2, -drive ** 2]) if level else [0j]
    states = []
    for square in sorted(root.real for root in roots if abs(root.imag) <= 1e-9 * abs(root)):
        amplitude = drive / (linear + cubic * square)
        flow = 1.0 / (1j * (1j * numbers['alpha'] - 4.0 * math.pi * frequency))
        own, mixed = flow * (linear + 2.0 * cubic * square), flow * cubic * amplitude ** 2
        rates = np.linalg.eigvals([[own, mixed], [np.conj(mixed), np.conj(own)]])
        states.append((amplitude, float(rates.real.max())))
    return states


def _sharp_numbers() -> dict:
    """Pressure of the run at _SHARP_Q, and the detuning [linewidths] and the amplitude [m] of its lower fold."""
    largest = math.sqrt(2.0 * _SHARP_SHIFT / (_steady_numbers()['cubic'] * _SHARP_Q)) * _omega0()
    shifts = np.linspace(1e-3, 0.99, 200001) * _SHARP_SHIFT
    detunings = shifts + np.sqrt(0.25 * (_SHARP_SHIFT / shifts - 1.0))
    fold = int(np.argmin(detunings))
    return {'pressure': _AREAL_DENSITY * _omega0() ** 2 * largest / _SHARP_Q, 'detuning': float(detunings[fold]),
            'amplitude': largest * math.sqrt(shifts[fold] / _SHARP_SHIFT)}


def _steady_specs():
    numbers = _steady_numbers()
    material = {**_FILM, 'sheet_youngs_modulus': _STRETCHING * (1.0 - _POISSON ** 2), 'plate_poisson_ratio': _POISSON,
                'rayleigh_alpha': numbers['alpha']}
    features = [FeatureSpec('load', 'pressure_load', ['all'], {'pressure': _sine(numbers['pressure'])}),
                FeatureSpec(_PROBE, 'field_probe', ['middle']), FeatureSpec('states', 'steady_states')]
    common = {'third_harmonic': False, 'state_tolerance': 1e-6, 'snapshots': 'last'}
    frequency = numbers['frequency']
    sharp = {name: value for name, value in material.items() if name != 'rayleigh_alpha'}
    sharp['loss_factor'] = 1.0 / _SHARP_Q
    push = FeatureSpec('load', 'pressure_load', ['all'], {'pressure': _sine(_sharp_numbers()['pressure'])})
    return {
        'sharp': _string('steady states of a driven string of very high Q', sharp, {}, StudySpec(
            type=NONLINEAR_VIBRATION_STUDY,
            settings={**common, 'sweep': 'frequency', 'frequency_range': 'resonance', 'window_modes': 1, 'n_points': 2,
                      'detuning_start': -1.0, 'detuning_stop': 0.5 * _SHARP_SHIFT, 'search_isolated': False}),
            [push, features[-1]]),
        'drive': _string('steady states of a driven string', material, {}, StudySpec(
            type=NONLINEAR_VIBRATION_STUDY,
            settings={**common, 'frequency_range': 'resonance', 'detuning': numbers['detuning'], 'window_modes': 1,
                      'drive_levels': list(_STEADY_LEVELS)}), features),
        'frequency': _string('steady states of a driven string over the frequency', material, {}, StudySpec(
            type=NONLINEAR_VIBRATION_STUDY,
            settings={**common, 'sweep': 'frequency', 'frequencies': [0.95 * frequency, frequency, 1.05 * frequency]}),
            features)}


def _estimated_bytes(count) -> int:
    """Estimated bytes of the states of run 'sharp' with n_points `count`: a number, or the parameter 'count' (50)."""
    from ...model.expressions import evaluate_parameters
    from ...model.meshing import estimate_memory
    spec = _steady_specs()['sharp']
    spec.parameters.append(ParameterSpec('count', 50.0))
    spec.study.settings['n_points'] = count
    estimate = estimate_memory(spec, evaluate_parameters(spec.parameters))
    return sum(size for label, size in estimate.host_items if 'displacements and residuals of the states' in label)


def _check_steady(results_by_name):
    numbers, sharp = _steady_numbers(), _sharp_numbers()
    errors = dict.fromkeys(('number of states', 'amplitude', 'phase', 'stable', 'growth rate', 'switching drives',
                            'drive frequency'), 0.0)
    tables = {}
    table = results_by_name['sharp'].result(_PHYSICS, 'states')
    folds = [row for row in (dict(zip(table['columns'], row)) for row in table['rows']) if row['fold']]
    errors['fold at high Q'] = 1.0 if len(folds) != 1 else max(
        abs(folds[0]['detuning'] / sharp['detuning'] - 1.0),
        abs(folds[0]['largest_displacement'] / sharp['amplitude'] - 1.0))
    errors['estimated states'] = max(abs(_estimated_bytes(count) / (25 * _estimated_bytes(2)) - 1.0)
                                     for count in (50, 'count'))
    for name in ('drive', 'frequency'):
        table = tables[name] = results_by_name[name].result(_PHYSICS, 'states')
        rows = [dict(zip(table['columns'], row)) for row in table['rows']]
        rows = [row for row in rows if not row['fold']]
        expected = [state for level, frequency in sorted({(row['drive_level'], row['frequency']) for row in rows})
                    for state in _steady_states(numbers, level, frequency)]
        errors['number of states'] += abs(len(rows) - len(expected)) + abs(
            {'drive': len(_STEADY_LEVELS), 'frequency': 3}[name] - len({(row['drive_level'], row['frequency'])
                                                                        for row in rows}))
        for row, (amplitude, growth) in zip(rows, expected):
            if amplitude:
                found = row[f'{_PROBE}_abs'] * np.exp(1j * row[f'{_PROBE}_phase'])
                errors['amplitude'] = max(errors['amplitude'], abs(abs(found) / abs(amplitude) - 1.0))
                errors['phase'] = max(errors['phase'], abs(np.angle(found / amplitude)))
            else:   # at rest: zeros, no phase
                errors['number of states'] += row[f'{_PROBE}_abs'] != 0.0 or not math.isnan(row[f'{_PROBE}_phase'])
            errors['stable'] += bool(row['stable']) != (growth < 0.0)
            errors['growth rate'] = max(errors['growth rate'], abs(row['growth_rate'] - growth) / numbers['alpha'])
    errors['drive frequency'] = abs(tables['drive']['fold_frequencies'][0] / numbers['frequency'] - 1.0) * _STEADY_Q
    expected = [drive * _AREAL_DENSITY / numbers['pressure'] for _, drive in _steady_folds(numbers)]
    measured = [tables['drive']['switch_on_level'], tables['drive']['switch_off_level']]
    errors['switching drives'] = max(abs(value / other - 1.0) for value, other in zip(measured, expected))
    tolerances = {'estimated states': 1e-9, 'fold at high Q': _SHARP_TOLERANCE, 'number of states': 0.5,
                  'amplitude': _STEADY_TOLERANCE, 'phase': _STEADY_TOLERANCE, 'stable': 0.5,
                  'growth rate': _STEADY_GROWTH_TOLERANCE, 'switching drives': _STEADY_TOLERANCE,
                  'drive frequency': _STEADY_TOLERANCE}
    return scaled_worst_result(errors, tolerances, switching_drives=measured, expected_drives=expected)


# ---- membrane_time_port_absorbing: a W = 0.2 mm guide (clamped walls) with absorbing rings on x_lo and x_hi, mode 1
# driven at 1.5 f_c by a time_domain_port on x_lo (smooth switch-on over 5 periods), 30 carrier periods: over the last 8
# the demodulated outgoing mode-1 power (reflections of both rings) stays below a fraction of the incident power and
# the work rate of the drive equals twice the incident power (both halves launched; the steady state stores nothing).
_GUIDE_WIDTH = 0.2e-3
_GUIDE_LENGTH = 0.6e-3
_GUIDE_H = _GUIDE_WIDTH / 16.0
_GUIDE_FACTOR = 1.5
_GUIDE_REFLECTION = 1e-2           # absorbing_reflection at normal incidence
_GUIDE_RING_CELLS = 48             # 0.6 mm ~ 1.7 guide wavelengths: sigma_max ~ 2.6 omega0
_GUIDE_STEPS_PER_PERIOD = 40
_GUIDE_PERIODS = 30
_GUIDE_AVERAGE_PERIODS = 8
_GUIDE_RISE_PERIODS = 5
_GUIDE_AMPLITUDE = 1e-9
_REFLECTED_POWER_LIMIT = 2e-2      # outgoing / incident power (|R|^2 of the rings ~ 1e-4 plus grading)
_WORK_RATE_TOLERANCE = 3e-2        # relative to 2 P_inc


def _guide_frequency():
    return _GUIDE_FACTOR * _wave_speed() / (2.0 * _GUIDE_WIDTH)


def _guide_specs():
    period = 1.0 / _guide_frequency()
    dt = period / _GUIDE_STEPS_PER_PERIOD
    settings = {'pml_x_lo': True, 'pml_x_hi': True, 'pml_cells': _GUIDE_RING_CELLS, 'time_integration': 'newmark',
                'time_step': dt, 'absorbing_reflection': _GUIDE_REFLECTION}
    features = [FeatureSpec('walls', 'clamped', ['y_lo', 'y_hi']),
                FeatureSpec('port', 'time_domain_port', ['x_lo'],
                            {'mode_count': 2, 'incident_mode': 1, 'amplitude': _GUIDE_AMPLITUDE,
                             'carrier_frequency': _guide_frequency(), 'envelope': 'smooth_step', 'switch_time': 0.0,
                             'rise_time': _GUIDE_RISE_PERIODS * period}),
                FeatureSpec('energy', 'energy_monitor')]
    return {'guide': ModelSpec(
        title='Self-test: membrane guide driven by a time-domain port between absorbing rings',
        domain=DomainSpec(size_x=_GUIDE_LENGTH, size_y=_GUIDE_WIDTH),
        materials=[MaterialSpec('film', properties=dict(_FILM), selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE, settings=settings, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_GUIDE_H)],
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _GUIDE_PERIODS * period}))}


def _check_guide(results_by_name):
    results = results_by_name['guide']
    port = results.result(_PHYSICS, 'port')
    times = np.asarray(port['x'], dtype=np.float64)
    period = 1.0 / _guide_frequency()
    window = times >= times[-1] - _GUIDE_AVERAGE_PERIODS * period
    incident = float(np.mean(np.asarray(port['series']['incident_power'])[window]))
    reflected = float(np.nanmean(np.asarray(port['series']['power_1'])[window]))
    energy = results.result(_PHYSICS, 'energy')
    energy_times = np.asarray(energy['x'], dtype=np.float64)
    work = np.asarray(energy['series']['work_done'], dtype=np.float64)
    late = energy_times >= energy_times[-1] - _GUIDE_AVERAGE_PERIODS * period
    rate = float(np.polyfit(energy_times[late], work[late], 1)[0]) if late.sum() > 2 else math.nan
    errors = {'reflected power': reflected / incident if incident > 0.0 else math.inf,
              'work rate': abs(rate / (2.0 * incident) - 1.0) if incident > 0.0 else math.inf}
    tolerances = {'reflected power': _REFLECTED_POWER_LIMIT, 'work rate': _WORK_RATE_TOLERANCE}
    return scaled_worst_result(errors, tolerances, incident_power=incident, reflected_power=reflected,
                               work_rate=rate, beta=port.get('beta'))


MEMBRANE_TRANSIENT_CASES = (
    SelfTestCase(
        'membrane_string_time_domain', 'Membrane: plucked string in the time domain, Rayleigh damping',
        f'A clamped 1D string (L = 1 mm, {_CELLS} P2 cells) started from w0 = A sin(pi x / L): newmark at T_1 / '
        f'{_NEWMARK_STEPS_PER_PERIOD} for {_PERIODS:g} periods, the mid probe against A cos(omega_dt t) with the Newmark '
        f'discrete frequency (2 / dt) atan(omega_1 dt / 2) to {_WAVE_TOLERANCE:g} A, the total energy against T A^2 '
        f'pi^2 / (4 L) to {_ENERGY_TOLERANCE:g} and dissipated_energy below {_CONSERVATION_TOLERANCE:g} of it; with '
        f'rayleigh_alpha = 2 zeta omega_1 (zeta = {_ZETA:g}, T_1 / {_DAMPED_STEPS_PER_PERIOD}, '
        f'fitted_frequency f_1) the probe against the exact decaying wave to {_FITTED_WAVE_TOLERANCE:g} A and the '
        f'logarithmic decrement of its maxima against 2 pi zeta / sqrt(1 - zeta^2) to {_DECREMENT_TOLERANCE:g}; the '
        'eigenfrequency study with rayleigh_alpha and rayleigh_beta (the damped quadratic problem): f and Q against '
        f'omega = sqrt(omega_1^2 - c^2 / 4) + j c / 2, c = alpha + beta omega_1^2, to {_EIGEN_TOLERANCE:g} / '
        f'{10.0 * _EIGEN_TOLERANCE:g}.',
        _string_specs, _check_string),
    SelfTestCase(
        'membrane_string_duffing', 'Membrane: tension from stretching (Duffing coefficients, nonlinear period)',
        f'The clamped string with C = E h / (1 - nu^2) = {_STRETCHING:g} N/m: the resonance_table modal_mass rho_s L / '
        '2, duffing_k3 = C pi^4 / (8 L^3) and amplitude_frequency_coefficient 3 C pi^2 / (32 T L^2) to '
        f'{_DUFFING_TOLERANCE:g}, amplitude_loss_coefficient (2 / 3) eta kappa and participation_length 2 L / 3 likewise; '
        'half of a clamped square film (triangles, in-plane displacement solved, symmetry plane): duffing_k3 = '
        f'{_SQUARE_K3:g} E h / L^2 at nu = {_POISSON:g} to {_SQUARE_TOLERANCE:g}, likewise the force 2 T on one side, the Q of a mobility '
        f'there, and participation_area 4 / 9 L^2; the string plucked at A with kappa A^2 = {_NONLINEAR_SHIFT:g} (newmark, T_1 / '
        f'{_NONLINEAR_STEPS_PER_PERIOD}, stretching fixed point): the period of the mid probe against the exact Duffing '
        f'period 4 K(m) / sqrt(omega_1^2 + e A^2) (x the Newmark lengthening) to {_NONLINEAR_PERIOD_TOLERANCE:g}.',
        _duffing_specs, _check_duffing),
    SelfTestCase(
        'membrane_string_steady_states', 'Membrane: steady states of a driven string that stretches',
        f'The string of the Duffing test under p sin(pi x / L) with rayleigh_alpha = omega_1 / {_STEADY_Q:g}, '
        'nonlinear_vibration study at rest and three drive levels, the frequency as detuning from the resonance the run '
        'finds (to its share of the linewidth), and at three typed frequencies: every state (number, amplitude, phase '
        f'to {_STEADY_TOLERANCE:g}, stable or not, growth rate to {_STEADY_GROWTH_TOLERANCE:g} alpha) and both switching '
        'drives against the cubic equation of one harmonic, which the string obeys exactly. Third run: loss_factor '
        f'{1.0 / _SHARP_Q:g} and a sweep of the frequency: detuning and amplitude of the fold below the bent resonance to '
        f'{_SHARP_TOLERANCE:g}; the estimated memory of the states follows n_points, a number or a parameter.',
        _steady_specs, _check_steady),
    SelfTestCase(
        'membrane_time_port_absorbing', 'Membrane: time-domain port between absorbing rings',
        f'A guide W = 0.2 mm (clamped walls) with absorbing rings ({_GUIDE_RING_CELLS} cells, reflection '
        f'{_GUIDE_REFLECTION:g}) on x_lo and x_hi, mode 1 driven at 1.5 f_c by a time_domain_port on x_lo (smooth '
        f'switch-on over {_GUIDE_RISE_PERIODS} periods, newmark T / {_GUIDE_STEPS_PER_PERIOD}, {_GUIDE_PERIODS} periods): '
        f'over the last {_GUIDE_AVERAGE_PERIODS} periods the outgoing mode-1 power below {_REFLECTED_POWER_LIMIT:g} of '
        f'the incident power and the work rate of the drive (energy_monitor work_done) within '
        f'{_WORK_RATE_TOLERANCE:g} of twice the incident power.',
        _guide_specs, _check_guide),
)
