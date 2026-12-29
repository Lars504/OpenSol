"""Self-tests of the membrane time domain and of the viscous / stretching extensions against closed forms: the plucked
1D string (Newmark period and energy conservation), its Rayleigh-damped decay (logarithmic decrement) and damped
eigenfrequency (quadratic eigenproblem Q), the Kirchhoff-Carrier string (Duffing columns of the resonance table and
the period of the nonlinear free vibration against the elliptic-integral period), and a guide driven by a time-domain
port between absorbing rings (reflected modal power, work rate = twice the incident power)."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, GLOBAL_DERIVED_OPERATION, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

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
    modes = _string('Kirchhoff-Carrier string modes', material, {'target_frequency': _omega0() / (2.0 * math.pi)},
                    StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
                    [FeatureSpec(_TABLE, 'resonance_table')])
    square = ModelSpec(
        title='Self-test: stretching of a clamped square film (half model)',
        domain=DomainSpec(size_x=0.5 * _SQUARE_SIDE, size_y=_SQUARE_SIDE),
        materials=[MaterialSpec('film', properties=material, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _MEMBRANE_TYPE,
                             settings={'target_frequency': _wave_speed() / (math.sqrt(2.0) * _SQUARE_SIDE)},
                             features=[FeatureSpec('edges', 'clamped', ['x_lo', 'y_lo', 'y_hi']),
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
    square = results_by_name['square'].result(_PHYSICS, _TABLE)
    k3 = float(dict(zip(square['columns'], square['rows'][0]))['duffing_k3'])
    modulus = _STRETCHING * (1.0 - _POISSON ** 2)
    square_mass = float(dict(zip(square['columns'], square['rows'][0]))['modal_mass'])
    errors['square mass'] = abs(square_mass / (0.25 * _AREAL_DENSITY * _SQUARE_SIDE ** 2) - 1.0)
    tolerances['square mass'] = _SQUARE_TOLERANCE
    errors['square k3'] = abs(k3 * _SQUARE_SIDE ** 2 / (_SQUARE_K3 * modulus) - 1.0)
    tolerances['square k3'] = _SQUARE_TOLERANCE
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
        f'{_DUFFING_TOLERANCE:g}; half of a clamped square film (triangles, in-plane displacement solved, symmetry plane): duffing_k3 = '
        f'{_SQUARE_K3:g} E h / L^2 at nu = {_POISSON:g} to {_SQUARE_TOLERANCE:g}; the string plucked at A with kappa A^2 = {_NONLINEAR_SHIFT:g} (newmark, T_1 / '
        f'{_NONLINEAR_STEPS_PER_PERIOD}, stretching fixed point): the period of the mid probe against the exact Duffing '
        f'period 4 K(m) / sqrt(omega_1^2 + e A^2) (x the Newmark lengthening) to {_NONLINEAR_PERIOD_TOLERANCE:g}.',
        _duffing_specs, _check_duffing),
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
