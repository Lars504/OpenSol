"""Self-tests of the plate type (definition_plate registers them): a simply supported square plate under a uniform
pressure against the Navier series of the Reissner-Mindlin plate (hard support: Kirchhoff + the shear term, thin and
thick), a clamped square plate against the Kirchhoff coefficient 0.00126532 q a^4 / D, the support force balance, the
first frequencies of a thin simply supported plate against the Kirchhoff modes, its free vibration (period, Newmark
energy conservation, Rayleigh decay), the dynamic amplification 2 of a step load and its buckling under a uniaxial
and a shear prestress; the time integrator with a negative Rayleigh coefficient. MITC3 is first order in the
moments: the tolerances are first estimates for a = 1 m on 16 x 16 cells."""
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...core.model_check import ModelCheck
from ...model.schema import (EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             SelfTestCase)
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs, scaled_worst_result
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec
from .selftests_beam import surface_volume

_PHYSICS = 'plate'
_TYPE = 'plate'   # = definition_plate.PLATE_TYPE_NAME (selftests import no definition)
_SIDE = 1.0
_CELLS = 16
_YOUNGS, _POISSON, _RHO = (float32_value(value) for value in (70e9, 0.3, 2700.0))
_PRESSURE = 1e3
_KAPPA = 5.0 / 6.0
_THIN, _THICK = 0.01, 0.1
_FACES = ['x_lo', 'x_hi', 'y_lo', 'y_hi']
_NAVIER_TOLERANCE = 2e-2
_CLAMPED_COEFFICIENT = 0.00126532   # w_centre D / (q a^4), clamped square Kirchhoff plate
_CLAMPED_TOLERANCE = 3e-2
_BALANCE_TOLERANCE = 1e-9
_NEGATIVE_DAMPING_STEPS = 50
_NEGATIVE_DAMPING_TOLERANCE = 1e-11   # round-off of 50 steps, amplitude ~ 2
_VOLUME_TOLERANCE = 1e-6   # mode_shapes: volume inside the drawn surface
_MODE_TOLERANCE = 3e-2


def _spec(title, thickness, support, study, features=(), settings=None):
    """A square plate a x a, aluminium, uniform triangles a / _CELLS, a centre point, cpu backend; settings: extra plate
    settings."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=_SIDE, size_y=_SIDE),
        geometry=[GeometrySpec('centre', 'point', {'x': 0.5 * _SIDE, 'y': 0.5 * _SIDE})],
        materials=[MaterialSpec('aluminium', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON,
                                                         'rho': _RHO}, selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings={'thickness': thickness, 'shear_correction': _KAPPA,
                                                        **(settings or {})},
                             features=[FeatureSpec('edges', support, list(_FACES)), *features])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_SIDE / _CELLS)],
        solver_defaults=cpu_defaults(), study=study)


def _flexural(thickness) -> float:
    return _YOUNGS * thickness ** 3 / (12.0 * (1.0 - _POISSON ** 2))


def navier_mindlin_centre(thickness, terms=399) -> float:
    """Centre deflection of the hard simply supported square Mindlin plate under q: sum over odd m, n of 16 q / (pi^2
    m n) [1 / (D K^2) + 1 / (kappa G h K)] sin(m pi / 2) sin(n pi / 2), K = pi^2 (m^2 + n^2) / a^2."""
    odd = np.arange(1, terms + 1, 2, dtype=np.float64)
    m, n = np.meshgrid(odd, odd, indexing='ij')
    wave = math.pi ** 2 * (m ** 2 + n ** 2) / _SIDE ** 2
    shear = _KAPPA * _YOUNGS / (2.0 * (1.0 + _POISSON)) * thickness
    signs = np.sin(m * math.pi / 2.0) * np.sin(n * math.pi / 2.0)
    coefficients = 16.0 * _PRESSURE / (math.pi ** 2 * m * n)
    return float(np.sum(coefficients * signs * (1.0 / (_flexural(thickness) * wave ** 2) + 1.0 / (shear * wave))))


# ---- plate_square_static: hard simply supported thin (a / h = 100) and thick (a / h = 10) plates and a clamped thin
# plate under q = 1 kPa: the centre deflection (probe), and the total support force -q a^2 (exact balance).
def _static_specs():
    stationary = StudySpec(type=STATIONARY_STUDY)
    features = [FeatureSpec('load', 'pressure', ['all'], {'pressure': _PRESSURE}),
                FeatureSpec('w_centre', 'plate_probe', ['centre'], {'component': 'w'})]
    return {'thin': _spec('Mindlin plate, simply supported, a / h = 100', _THIN, 'simply_supported', stationary,
                          features),
            'thick': _spec('Mindlin plate, simply supported, a / h = 10', _THICK, 'simply_supported', stationary,
                           features),
            'clamped': _spec('Mindlin plate, clamped, a / h = 100', _THIN, 'clamped', stationary, features)}


def _centre(results) -> float:
    return float(np.asarray(results.result(_PHYSICS, 'w_centre')['values'], dtype=np.float64)[-1])


def _check_static(results_by_name):
    errors, tolerances, details = {}, {}, {}
    for name, thickness in (('thin', _THIN), ('thick', _THICK)):
        expected = navier_mindlin_centre(thickness)
        measured = _centre(results_by_name[name])
        errors[f'{name} w_centre'] = abs(measured / expected - 1.0)
        tolerances[f'{name} w_centre'] = _NAVIER_TOLERANCE
        details[name] = (measured, expected)
    expected = _CLAMPED_COEFFICIENT * _PRESSURE * _SIDE ** 4 / _flexural(_THIN)
    measured = _centre(results_by_name['clamped'])
    errors['clamped w_centre'], tolerances['clamped w_centre'] = abs(measured / expected - 1.0), _CLAMPED_TOLERANCE
    details['clamped'] = (measured, expected)
    for name in ('thin', 'thick', 'clamped'):
        force = float(results_by_name[name].result(_PHYSICS, 'edges')['F_z'])
        errors[f'{name} balance'] = abs(force / (-_PRESSURE * _SIDE ** 2) - 1.0)
        tolerances[f'{name} balance'] = _BALANCE_TOLERANCE
    return scaled_worst_result(errors, tolerances, values=details)


# ---- plate_square_modes: thin (a / h = 100) hard simply supported plate, three modes: f_11 and the pair f_12 = f_21 =
# 2.5 f_11 against the Kirchhoff omega_mn = pi^2 (m^2 + n^2) / a^2 sqrt(D / (rho h)) (the Mindlin shift is ~4e-4).
def _modes_specs():
    return {'modes': _spec('Mindlin plate, simply supported square, modes', _THIN, 'simply_supported',
                           StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 3}),
                           [FeatureSpec('modes', 'resonance_table'), FeatureSpec('shapes', 'mode_shapes')])}


def _check_modes(results_by_name):
    base = math.sqrt(_flexural(_THIN) / (_RHO * _THIN)) * math.pi / (2.0 * _SIDE ** 2)   # f_11 / 2
    expected = [2.0 * base, 5.0 * base, 5.0 * base]
    rows = results_by_name['modes'].result(_PHYSICS, 'modes')['rows']
    if len(rows) < 3:
        raise ValueError(f'expected 3 plate modes, got {len(rows)}')
    measured = sorted(float(row[1]) for row in rows)[:3]
    errors = {f'f_{index}': abs(value / reference - 1.0)
              for index, (value, reference) in enumerate(zip(measured, expected), start=1)}
    tolerances = {name: _MODE_TOLERANCE for name in errors}
    shapes = results_by_name['modes'].result(_PHYSICS, 'shapes')
    w = shapes['displacement_re'][int(np.argmin(shapes['frequency'])), :, 2]
    x, y = shapes['nodes'][:, 0], shapes['nodes'][:, 1]
    errors['shape_1'] = float(np.abs(w - np.sin(math.pi * x / _SIDE) * np.sin(math.pi * y / _SIDE)).max())
    errors['drawn volume'] = abs(surface_volume(shapes) / (_SIDE ** 2 * _THIN) - 1.0)
    tolerances.update({'shape_1': _MODE_TOLERANCE, 'drawn volume': _VOLUME_TOLERANCE})
    return scaled_worst_result(errors, tolerances, frequency_expected=expected, frequency_measured=measured)


# ---- time_dependent and buckling: the thin (a / h = 100) hard simply supported square plate on the same 16 x 16 mesh;
# dt = 2^-12 s (binary exact: the runs take exactly the counted steps) ~ T_11 / 85 (f_11 ~ 48 Hz).
_DT = 2.0 ** -12
_AMPLITUDE = 1e-3          # initial w of the free vibration [m]
_FREE_STEPS = 184          # ~2.2 periods of mode 11: four zero crossings, two interior peaks
_STEP_STEPS = 64           # ~0.75 period: the step-load peak at T / 2
_RAMP_STEPS = 4
_RAYLEIGH_ALPHA = 20.0     # 1/s: the mode amplitude decays as exp(-alpha t / 2)
_PERIOD_TOLERANCE = 5e-3   # against the discrete omega_11 with the Newmark period elongation
_KIRCHHOFF_TOLERANCE = 3e-2
_ENERGY_TOLERANCE = 1e-8
_DECAY_TOLERANCE = 1e-2
_DAF_TOLERANCE = {'newmark': 1e-2, 'generalized_alpha': 2e-2}
_PEAK_TIME_TOLERANCE = {'newmark': 1e-2, 'generalized_alpha': 2e-2}
_RAMP_TOLERANCE = 1e-8
_BUCKLING_LOAD = 1e3       # |N| of the prestress [N/m]
_BUCKLING_K = {'uniaxial': 4.0, 'shear': 9.34}   # N_cr = k pi^2 D / a^2 (Kirchhoff, simply supported square)
_BUCKLING_TOLERANCE = {'uniaxial': 3e-2, 'shear': 5e-2}


def _sine(amplitude) -> str:
    return f'{amplitude!r}*sin(pi*x/{_SIDE!r})*sin(pi*y/{_SIDE!r})'


def _sine_initial_values() -> dict:
    """w = A sin(pi x / a) sin(pi y / a) with the thin-plate rotations beta = -grad w, at rest."""
    slope = _AMPLITUDE * math.pi / _SIDE
    return {'w': _sine(_AMPLITUDE),
            'rotation_x': f'{-slope!r}*cos(pi*x/{_SIDE!r})*sin(pi*y/{_SIDE!r})',
            'rotation_y': f'{-slope!r}*sin(pi*x/{_SIDE!r})*cos(pi*y/{_SIDE!r})',
            'velocity_w': 0.0, 'velocity_rotation_x': 0.0, 'velocity_rotation_y': 0.0}


def _kirchhoff_omega() -> float:
    return 2.0 * math.pi ** 2 / _SIDE ** 2 * math.sqrt(_flexural(_THIN) / (_RHO * _THIN))


def _newmark_omega(omega) -> float:
    """The trapezoidal rule's frequency of an undamped mode: (2 / dt) atan(omega dt / 2)."""
    return 2.0 / _DT * math.atan(0.5 * omega * _DT)


def _eigen_spec(title):
    return _spec(title, _THIN, 'simply_supported', StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}),
                 [FeatureSpec('modes', 'resonance_table')])


def _first_omega(results) -> float:
    rows = results.result(_PHYSICS, 'modes')['rows']
    if not rows:
        raise ValueError('expected a plate mode, got none')
    return 2.0 * math.pi * float(rows[0][1])


def _timed(steps) -> StudySpec:
    return StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': steps * _DT})


def _series(results, name, steps):
    series = results.result(_PHYSICS, name)
    times = np.asarray(series['t'], dtype=np.float64)
    values = np.asarray(series['values'], dtype=np.float64)
    if times.size != steps:
        raise ValueError(f'{name}: expected {steps} samples (one per step), got {times.size}')
    return times, values


def _crossings(times, values) -> np.ndarray:
    """Zero crossings of a sampled series (linear interpolation)."""
    index = np.flatnonzero(np.signbit(values[1:]) != np.signbit(values[:-1]))
    t0, t1, v0, v1 = times[index], times[index + 1], values[index], values[index + 1]
    return t0 - v0 * (t1 - t0) / (v1 - v0)


def _parabola_peak(times, values, index):
    """(time, value) of the vertex of the parabola through samples index - 1, index, index + 1."""
    before, centre, after = values[index - 1], values[index], values[index + 1]
    curvature = before - 2.0 * centre + after
    shift = 0.5 * (before - after) / curvature
    return times[index] + shift * (times[index + 1] - times[index]), centre - 0.25 * (before - after) * shift


def _interior_peaks(times, values) -> list:
    """Parabolic (time, value) of the interior local maxima with a positive value."""
    index = np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:]) & (values[1:-1] > 0.0)) + 1
    return [_parabola_peak(times, values, int(k)) for k in index]


# ---- plate_newmark_free_vibration: the plate released at rest from the sine shape (initial_values, beta = -grad w):
# the centre deflection's period from its zero crossings against the plate's own omega_11 on the same mesh with the
# Newmark elongation and the Kirchhoff omega_11 (MITC3 discretisation); the total energy monitor constant (Newmark
# conserves 1/2 v.M v + 1/2 u.K u of a free undamped linear system to round-off); with C = alpha M every mode decays
# as exp(-alpha t / 2): the ratio of two successive peaks.
def _free_vibration_specs():
    common = {'time_integration': 'newmark', 'time_step': _DT}
    features = [FeatureSpec('start', 'initial_values', ['all'], _sine_initial_values()),
                FeatureSpec('w_centre', 'plate_probe', ['centre'], {'component': 'w'}),
                FeatureSpec('energy', 'energy_monitor', params={'quantity': 'total_energy'})]
    return {'eigen': _eigen_spec('Mindlin plate, simply supported square, mode 11'),
            'free': _spec('Mindlin plate, free vibration (Newmark)', _THIN, 'simply_supported',
                          _timed(_FREE_STEPS), features, common),
            'damped': _spec('Mindlin plate, free vibration with mass damping (Newmark)', _THIN, 'simply_supported',
                            _timed(_FREE_STEPS), features, {**common, 'rayleigh_alpha': _RAYLEIGH_ALPHA})}


def _check_free_vibration(results_by_name):
    omega_mesh = _first_omega(results_by_name['eigen'])
    times, values = _series(results_by_name['free'], 'w_centre', _FREE_STEPS)
    crossings = _crossings(times, values)
    if crossings.size < 4:
        raise ValueError(f'expected at least 4 zero crossings of w_centre, got {crossings.size}')
    period = 2.0 * (crossings[-1] - crossings[0]) / (crossings.size - 1)
    omega = 2.0 * math.pi / period
    errors = {'period vs mesh mode': abs(omega / _newmark_omega(omega_mesh) - 1.0),
              'period vs Kirchhoff': abs(omega / _newmark_omega(_kirchhoff_omega()) - 1.0)}
    tolerances = {'period vs mesh mode': _PERIOD_TOLERANCE, 'period vs Kirchhoff': _KIRCHHOFF_TOLERANCE}
    _, energy = _series(results_by_name['free'], 'energy', _FREE_STEPS)
    errors['energy drift'] = float(energy.max() - energy.min()) / float(energy.max())
    tolerances['energy drift'] = _ENERGY_TOLERANCE
    peaks = _interior_peaks(*_series(results_by_name['damped'], 'w_centre', _FREE_STEPS))
    if len(peaks) < 2:
        raise ValueError(f'expected two interior peaks of the damped w_centre, got {len(peaks)}')
    (t1, w1), (t2, w2) = peaks[:2]
    expected_ratio = math.exp(-0.5 * _RAYLEIGH_ALPHA * (t2 - t1))
    errors['damped decay'] = abs((w2 / w1) / expected_ratio - 1.0)
    tolerances['damped decay'] = _DECAY_TOLERANCE
    return scaled_worst_result(errors, tolerances, omega_measured=omega, omega_mesh=omega_mesh,
                               omega_kirchhoff=_kirchhoff_omega(), energy_initial=float(energy[0]),
                               decay_ratio=(w2 / w1, expected_ratio))


# ---- plate_step_load_amplification: the sine pressure p0 sin(pi x / a) sin(pi y / a) applied at t = 0 (mostly mode 11)
# gives w_c(t) = w_s (1 - cos(omega~ t)): the peak (parabolic) is twice the static centre deflection of a stationary
# run on the same mesh at t = pi / omega~ (Newmark exact elongation; generalized_alpha rho_inf 0.8 within its numerical
# damping); a quasi_static ramp time_factor t / t_end ends on the static deflection.
def _step_load_specs():
    load = FeatureSpec('load', 'pressure', ['all'], {'pressure': _sine(_PRESSURE), 'time_factor': 1.0})
    probe = FeatureSpec('w_centre', 'plate_probe', ['centre'], {'component': 'w'})
    specs = {'eigen': _eigen_spec('Mindlin plate, simply supported square, mode 11'),
             'static': _spec('Mindlin plate, sine pressure (static)', _THIN, 'simply_supported',
                             StudySpec(type=STATIONARY_STUDY), [load, probe])}
    for name in _DAF_TOLERANCE:
        specs[name] = _spec(f'Mindlin plate, sine step pressure ({name})', _THIN, 'simply_supported',
                            _timed(_STEP_STEPS), [load, probe],
                            {'time_integration': name, 'time_step': _DT, 'rho_infinity': 0.8})
    end = _RAMP_STEPS * _DT
    ramp = FeatureSpec('load', 'pressure', ['all'], {'pressure': _sine(_PRESSURE), 'time_factor': f't/{end!r}'})
    specs['ramp'] = _spec('Mindlin plate, sine pressure ramp (quasi_static)', _THIN, 'simply_supported',
                          _timed(_RAMP_STEPS), [ramp, probe], {'time_integration': 'quasi_static', 'time_step': _DT})
    return specs


def _check_step_load(results_by_name):
    static = _centre(results_by_name['static'])
    half_period = math.pi / _newmark_omega(_first_omega(results_by_name['eigen']))
    errors, tolerances, details = {}, {}, {}
    for name, tolerance in _DAF_TOLERANCE.items():
        times, values = _series(results_by_name[name], 'w_centre', _STEP_STEPS)
        index = int(np.argmax(values / static))
        if not 0 < index < values.size - 1:
            raise ValueError(f'{name}: the peak deflection is not inside the run (sample {index})')
        peak_time, peak = _parabola_peak(times, values, index)
        errors[f'{name} amplification'] = abs(peak / static / 2.0 - 1.0)
        tolerances[f'{name} amplification'] = tolerance
        errors[f'{name} peak time'] = abs(peak_time / half_period - 1.0)
        tolerances[f'{name} peak time'] = _PEAK_TIME_TOLERANCE[name]
        details[name] = (peak / static, peak_time)
    _, ramp = _series(results_by_name['ramp'], 'w_centre', _RAMP_STEPS)
    errors['quasi_static ramp end'] = abs(ramp[-1] / static - 1.0)
    tolerances['quasi_static ramp end'] = _RAMP_TOLERANCE
    return scaled_worst_result(errors, tolerances, static=static, half_period=half_period, values=details)


# ---- plate_prestress_buckling: uniform prestress, no transverse load: N_xx = -N0 (k = 4, one half-wave each way) and
# the pure shear N_xy = N0 (k ~ 9.34, a diagonal mode; either sign buckles); lambda N0 against k pi^2 D / a^2 (thin
# Kirchhoff plate; the Mindlin shift is ~1e-3 at a / h = 100).
def _buckling_specs():
    prestress = {'uniaxial': {'prestress_n_xx': -_BUCKLING_LOAD}, 'shear': {'prestress_n_xy': _BUCKLING_LOAD}}
    return {name: _spec(f'Mindlin plate, {name} prestress buckling', _THIN, 'simply_supported',
                        StudySpec(type=LINEAR_BUCKLING_STUDY, settings={'n_modes': 1}),
                        [FeatureSpec('loads', 'buckling_table')], settings)
            for name, settings in prestress.items()}


def _check_buckling(results_by_name):
    errors, tolerances, details = {}, {}, {}
    for name, k in _BUCKLING_K.items():
        rows = results_by_name[name].result(_PHYSICS, 'loads')['rows']
        if not rows:
            raise ValueError(f'{name}: expected a buckling mode, got none')
        measured = float(rows[0][1])
        expected = k * math.pi ** 2 * _flexural(_THIN) / (_SIDE ** 2 * _BUCKLING_LOAD)
        errors[name], tolerances[name] = abs(measured / expected - 1.0), _BUCKLING_TOLERANCE[name]
        details[name] = (measured, expected)
    return scaled_worst_result(errors, tolerances, load_factors=details)


def _check_negative_damping(_results) -> dict:
    """One oscillator (M = 1, K = 4) with a lone negative Rayleigh coefficient: refused by default; overridden, Newmark
    from a consistent start is the Cayley map (I - dt A / 2)^-1 (I + dt A / 2) of the state (u, v)."""
    import scipy.sparse

    from .plate_shell_dynamics import LinearDynamics
    checks, reports = SubChecks(), []
    stiffness, mass, dt = 4.0, 1.0, 0.1
    for name, alpha, beta in (('alpha', -0.3, 0.0), ('beta', 0.0, -0.02)):
        checks.add_raises(f'{name} refused by default',
                          lambda alpha=alpha, beta=beta: LinearDynamics('test', 'newmark', 1.0, alpha, beta))
        domain = SimpleNamespace(model_check=ModelCheck('warning', report=reports.append))
        dynamics = LinearDynamics('test', 'newmark', 1.0, alpha, beta, domain=domain)
        dynamics.bind(*(scipy.sparse.csr_matrix([[value]]) for value in (stiffness, mass)), [0])
        half = 0.5 * dt * np.array([[0.0, 1.0], [-stiffness / mass, -(alpha * mass + beta * stiffness) / mass]])
        step = np.linalg.solve(np.eye(2) - half, np.eye(2) + half)
        load, state = np.zeros(1), np.array([1.0, 0.0])
        u, v = np.ones(1), np.zeros(1)
        a = dynamics.initial_acceleration(u, v, load)
        for _ in range(_NEGATIVE_DAMPING_STEPS):
            u, v, a = dynamics.step(u, v, a, load, load, dt)
            state = step @ state
        checks.add_error(f'{name} overridden', np.abs(np.array([u[0], v[0]]) - state).max(),
                         _NEGATIVE_DAMPING_TOLERANCE)
    checks.add('each override reported once', len(reports) == 2, value=len(reports))
    return checks.result()


PLATE_CASES = (
    SelfTestCase(
        name='plate_square_static',
        label='Plate: square plate under pressure (Navier Mindlin series, clamped Kirchhoff coefficient)',
        description=('Hard simply supported square plates (a / h = 100 and 10) and a clamped one (a / h = 100) under a '
                     'uniform pressure, MITC3 on 16 x 16 cells: centre deflection against the Mindlin Navier series '
                     f'({_NAVIER_TOLERANCE:g}) and 0.00126532 q a^4 / D ({_CLAMPED_TOLERANCE:g}), support force '
                     f'balance ({_BALANCE_TOLERANCE:g}). measured = error in tolerance units, tolerance 1.'),
        specs=_static_specs, check=_check_static),
    SelfTestCase(
        name='plate_square_modes',
        label='Plate: simply supported square plate frequencies',
        description=('A thin hard simply supported square plate (a / h = 100, MITC3 on 16 x 16 cells): f_11, f_12 and '
                     f'f_21 against the Kirchhoff plate formula, and the mode_shapes surface of mode 1 against '
                     f'sin(pi x / a) sin(pi y / a), within {_MODE_TOLERANCE:g}; its enclosed volume a^2 h. measured = '
                     'error in tolerance units, tolerance 1.'),
        specs=_modes_specs, check=_check_modes),
    SelfTestCase(
        name='plate_newmark_free_vibration',
        label='Plate: free vibration from a sine shape (period, energy conservation, mass damping)',
        description=('The thin simply supported square plate released at rest from w = A sin(pi x) sin(pi y) '
                     '(initial_values, Newmark, dt ~ T_11 / 85, 2.2 periods): the centre period against the mesh '
                     f'omega_11 with the Newmark elongation ({_PERIOD_TOLERANCE:g}) and the Kirchhoff one '
                     f'({_KIRCHHOFF_TOLERANCE:g}), the total energy monitor constant ({_ENERGY_TOLERANCE:g}), and with '
                     f'rayleigh_alpha the peak ratio exp(-alpha dT / 2) ({_DECAY_TOLERANCE:g}). measured = error in '
                     'tolerance units, tolerance 1.'),
        specs=_free_vibration_specs, check=_check_free_vibration),
    SelfTestCase(
        name='plate_step_load_amplification',
        label='Plate: suddenly applied sine pressure (dynamic amplification 2, quasi-static ramp)',
        description=('The thin simply supported square plate under a sine pressure from t = 0: the peak centre '
                     'deflection twice the static one at half the (Newmark-elongated) period of mode 11, Newmark '
                     f"{_DAF_TOLERANCE['newmark']:g} and generalized-alpha (rho_inf 0.8) "
                     f"{_DAF_TOLERANCE['generalized_alpha']:g}; a quasi_static ramp ends on the static deflection "
                     f'({_RAMP_TOLERANCE:g}). measured = error in tolerance units, tolerance 1.'),
        specs=_step_load_specs, check=_check_step_load),
    SelfTestCase(
        name='plate_prestress_buckling',
        label='Plate: simply supported square plate buckling under uniaxial and shear prestress',
        description=('The thin simply supported square plate (16 x 16 cells) with a uniform prestress: N_cr = k pi^2 '
                     f"D / a^2 with k = 4 under N_xx ({_BUCKLING_TOLERANCE['uniaxial']:g}) and k = 9.34 under N_xy "
                     f"({_BUCKLING_TOLERANCE['shear']:g}). measured = error in tolerance units, tolerance 1."),
        specs=_buckling_specs, check=_check_buckling),
    SelfTestCase(
        name='structural_negative_rayleigh',
        label='Plate / shell dynamics: a lone negative Rayleigh coefficient',
        description=('CPU check of plate_shell_dynamics.LinearDynamics on one oscillator with only rayleigh_alpha or '
                     'only rayleigh_beta set, negative: refused by default, and with model_check warning 50 Newmark '
                     'steps equal the Cayley map of the damped oscillator (the growing damping is used, not dropped; '
                     f'{_NEGATIVE_DAMPING_TOLERANCE:g}). error = number of failed sub-checks, tolerance 0.'),
        specs=no_runs, check=_check_negative_damping, max_wall_time=30.0),
)
