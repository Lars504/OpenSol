"""Self-tests of pressure_acoustics_transient: a 1D duct with rho c absorbing ends (an initial Gaussian splitting into
d'Alembert halves, Newmark P2 and explicit P1; a piston pulse p = rho c v(t - x / c)) and an axisymmetric monopole
against the free field rho Q'(t - r / c) / (4 pi r) before any wall echo; every run also judges its
acoustic_energy_balance record. CPU backend, one duct run repeated on the gpu (the 'linear' role's auto back end)."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase, SelfTestVariant
from ...model.selftest_helpers import normalized_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

TYPE_NAME = 'pressure_acoustics_transient'   # = definition_transient.TYPE_NAME (selftests never import definitions)
PHYSICS = 'pressure_acoustics_transient'
_RHO, _C = 1.2, 343.0
_GPU_VARIANTS = (SelfTestVariant('gpu', tolerance=1.0, backend='gpu', runs=('pulse_newmark',)),)
_BALANCE_TOLERANCE = 1e-6    # acoustic_energy_balance residual (the discrete identity holds to round-off)

# ---- 1. duct: x in [0, _DUCT_LENGTH], sound-hard side walls, rho c impedance on x_lo / x_hi ----
# pulse runs: p(x, 0) = exp(-((x - _PULSE_CENTRE) / _PULSE_SIGMA)^2), at rest: p = (g(x - c t) + g(x + c t)) / 2, the
# halves leaving through the absorbing ends (exact at normal incidence). piston: the outline of a rigid plug over the
# first _PISTON_PLUG of the duct moves with v(t) = _PISTON_VELOCITY exp(-((t - _PISTON_DELAY) / _PISTON_WIDTH)^2) into
# the fluid (its pieces along the duct walls border no fluid and drive nothing), x_hi absorbs:
# p = rho c v(t - (x - plug) / c).
_DUCT_LENGTH = 1.0           # m
_DUCT_WIDTH = 0.005          # m: one Newmark element (a 1D field)
_PULSE_CENTRE = 0.5          # m
_PULSE_SIGMA = 0.03          # m
_PULSE_PROBES = (0.55, 0.7, 0.85)   # m
_PULSE_DURATION = 2.1e-3     # s: both halves have left; an echo of x_hi would peak at x = 0.85 m at 1.9 ms
_PISTON_VELOCITY = 1e-3      # m/s
_PISTON_WIDTH = 1e-4         # s (c w = 3.4 cm)
_PISTON_DELAY = 4e-4         # s
_PISTON_PROBES = (0.2, 0.35, 0.5)   # m
_PISTON_DURATION = 2.2e-3    # s: the pulse has passed x = 0.5 m (0.4 ms + 1.46 ms + 3 w)
_NEWMARK_ELEMENT = 0.005     # m, P2
_PISTON_PLUG = _NEWMARK_ELEMENT   # m
_NEWMARK_STEP = 2e-6         # s: lags a pulse exp(-(t / w)^2) by ~0.33 t dt^2 / w^3 of its peak (~2e-3 here)
_EXPLICIT_ELEMENT = 0.0025   # m, P1 lumped (CFL step ~0.6 h / c; error ~5e-3)
_EXPLICIT_STEP_BOUND = 1e-5  # s: above the CFL step, which therefore sets dt
_DUCT_TOLERANCE = {'pulse_newmark': 5e-3, 'pulse_explicit': 2e-2, 'piston_newmark': 5e-3}   # of the peak

# ---- 2. axisymmetric monopole: (r, z) in [0, _MONOPOLE_RADIUS] x [0, _MONOPOLE_HEIGHT], rho c impedance on x_hi /
# y_lo / y_hi, Q(t) = _MONOPOLE_FLOW exp(-((t - _MONOPOLE_DELAY) / _MONOPOLE_WIDTH)^2) on the axis at z0: free field
# p = rho Q'(t - r / c) / (4 pi r) until the first wall echo (path >= 0.29 m: 3 widths before its centre, 1 ms) ----
_MONOPOLE_RADIUS = 0.2       # m
_MONOPOLE_HEIGHT = 0.4       # m
_MONOPOLE_SOURCE = (0.0, 0.2)
_MONOPOLE_PROBES = ((0.0, 0.31), (0.1, 0.2), (0.06, 0.28))   # m: 0.11, 0.1, 0.1 from the source
_MONOPOLE_FLOW = 1e-4        # m^3/s (peak rho Q' / (4 pi 0.1 m) ~ 1 Pa)
_MONOPOLE_WIDTH = 8e-5       # s
_MONOPOLE_DELAY = 4e-4       # s
_MONOPOLE_DURATION = 1.0e-3  # s: the pulse has passed every probe (0.4 + 0.32 + 0.24 ms)
_MONOPOLE_ELEMENT = 0.007    # m, P2
_MONOPOLE_STEP = 3e-6        # s
_MONOPOLE_TOLERANCE = 3e-2   # of each probe's peak (the point source's discretisation near field)


def _gaussian(argument):
    return np.exp(-argument * argument)


def _probe_geometry(points):
    """(point geometry, pressure_probe features) of (x, y) tuples."""
    geometry, features = [], []
    for index, (x, y) in enumerate(points):
        geometry.append(GeometrySpec(f'p{index}', 'point', {'x': x, 'y': y}))
        features.append(FeatureSpec(f'probe{index}', 'pressure_probe', [f'p{index}']))
    return geometry, features


def _model(title, domain, geometry, features, element, settings, duration):
    return ModelSpec(
        title=title, domain=domain, geometry=list(geometry),
        materials=[MaterialSpec('air', properties={'rho': _RHO, 'sound_speed': _C}, selection=['all'])],
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=dict(settings), features=list(features))],
        meshes=[MeshSpec(name='fluid', kind=TRIANGLE_MESH, mode='uniform', dx=element)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration},
                        stored_fields=[f'{PHYSICS}.p']))


def _duct_spec(run):
    absorbing = [FeatureSpec('absorbing', 'impedance', ['x_lo', 'x_hi'] if run != 'piston_newmark' else ['x_hi'])]
    if run == 'piston_newmark':
        geometry, probes = _probe_geometry([(x, 0.5 * _DUCT_WIDTH) for x in _PISTON_PROBES])
        geometry.append(GeometrySpec('plug', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _PISTON_PLUG,
                                                           'y1': _DUCT_WIDTH}))
        drive = [FeatureSpec('rigid', 'rigid_obstacle', ['plug']),
                 FeatureSpec('piston', 'vibrating_boundary', ['plug'], {
                     'quantity': 'velocity', 'signal': 'gaussian_pulse', 'amplitude': _PISTON_VELOCITY,
                     'width': _PISTON_WIDTH, 'delay': _PISTON_DELAY})]
        duration = _PISTON_DURATION
    else:
        geometry, probes = _probe_geometry([(x, 0.5 * _DUCT_WIDTH) for x in _PULSE_PROBES])
        drive = [FeatureSpec('pulse', 'initial_pressure', ['all'], {
            'pressure': f'exp(-((x - {_PULSE_CENTRE!r}) / {_PULSE_SIGMA!r})**2)'})]
        duration = _PULSE_DURATION
    explicit = run == 'pulse_explicit'
    settings = {'discretization': 'linear' if explicit else 'quadratic',
                'scheme': 'explicit' if explicit else 'newmark',
                'time_step': _EXPLICIT_STEP_BOUND if explicit else _NEWMARK_STEP}
    return _model(f'Self-test: transient duct ({run})', DomainSpec(size_x=_DUCT_LENGTH, size_y=_DUCT_WIDTH), geometry,
                  drive + absorbing + probes, _EXPLICIT_ELEMENT if explicit else _NEWMARK_ELEMENT, settings, duration)


def _duct_expected(run, x, times):
    if run == 'piston_newmark':
        return _RHO * _C * _PISTON_VELOCITY * _gaussian(
            (times - (x - _PISTON_PLUG) / _C - _PISTON_DELAY) / _PISTON_WIDTH)
    return 0.5 * (_gaussian((x - _C * times - _PULSE_CENTRE) / _PULSE_SIGMA)
                  + _gaussian((x + _C * times - _PULSE_CENTRE) / _PULSE_SIGMA))


def _monopole_spec():
    geometry, probes = _probe_geometry(_MONOPOLE_PROBES)
    geometry.append(GeometrySpec('source', 'point', {'x': _MONOPOLE_SOURCE[0], 'y': _MONOPOLE_SOURCE[1]}))
    features = [FeatureSpec('monopole', 'point_source', ['source'], {
                    'signal': 'gaussian_pulse', 'amplitude': _MONOPOLE_FLOW, 'width': _MONOPOLE_WIDTH,
                    'delay': _MONOPOLE_DELAY}),
                FeatureSpec('absorbing', 'impedance', ['x_hi', 'y_lo', 'y_hi'])] + probes
    settings = {'geometry': 'axisymmetric', 'discretization': 'quadratic', 'scheme': 'newmark',
                'time_step': _MONOPOLE_STEP}
    return _model('Self-test: transient axisymmetric monopole', DomainSpec(size_x=_MONOPOLE_RADIUS,
                                                                            size_y=_MONOPOLE_HEIGHT),
                  geometry, features, _MONOPOLE_ELEMENT, settings, _MONOPOLE_DURATION)


def _monopole_expected(point, times):
    distance = math.hypot(point[0] - _MONOPOLE_SOURCE[0], point[1] - _MONOPOLE_SOURCE[1])
    retarded = times - distance / _C - _MONOPOLE_DELAY
    rate = -2.0 * retarded / _MONOPOLE_WIDTH ** 2 * _MONOPOLE_FLOW * _gaussian(retarded / _MONOPOLE_WIDTH)
    return _RHO * rate / (4.0 * math.pi * distance)


def _series(results, index):
    probe = results.result(PHYSICS, f'probe{index}')
    return np.asarray(probe['t'], dtype=np.float64), np.asarray(probe['values'], dtype=np.float64)


def _balance_residual(results) -> float:
    """The worst acoustic_energy_balance residual of the run's conservation record (NaN when it has none)."""
    record = results.summary().get('conservation') or {}
    residuals = [float(check['residual']) for check in record.get('checks') or ()
                 if check.get('check') == 'acoustic_energy_balance']
    return max(residuals) if residuals else float('nan')


def _probe_error(times, measured, expected, scale):
    if times.size < 2 or measured.shape != expected.shape:
        return float('nan')
    return float(np.max(np.abs(measured - expected))) / scale


def _check_duct(results_by_name):
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        positions = _PISTON_PROBES if run == 'piston_newmark' else _PULSE_PROBES
        scale = _RHO * _C * _PISTON_VELOCITY if run == 'piston_newmark' else 0.5
        worst, samples = 0.0, 0
        for index, x in enumerate(positions):
            times, measured = _series(results, index)
            worst = max(worst, _probe_error(times, measured, _duct_expected(run, x, times), scale))
            samples = max(samples, times.size)
        errors[run] = worst
        tolerances[run] = _DUCT_TOLERANCE[run]
        errors[f'{run} energy balance'] = _balance_residual(results)
        tolerances[f'{run} energy balance'] = _BALANCE_TOLERANCE
        details[run] = {'samples': samples}
    return normalized_result({item: errors[item] / tolerances[item] for item in errors}, details, errors=errors,
                             tolerances=tolerances)


def _check_monopole(results_by_name):
    results = results_by_name['monopole']
    errors, tolerances, details = {}, {}, {}
    for index, point in enumerate(_MONOPOLE_PROBES):
        times, measured = _series(results, index)
        expected = _monopole_expected(point, times)
        scale = float(np.max(np.abs(expected))) if expected.size else float('nan')
        errors[f'probe {point}'] = _probe_error(times, measured, expected, scale)
        tolerances[f'probe {point}'] = _MONOPOLE_TOLERANCE
        details[f'probe {point}'] = {'peak_expected': scale,
                                     'peak_measured': float(np.max(np.abs(measured))) if measured.size else None}
    errors['energy balance'] = _balance_residual(results)
    tolerances['energy balance'] = _BALANCE_TOLERANCE
    return normalized_result({item: errors[item] / tolerances[item] for item in errors}, details, errors=errors,
                             tolerances=tolerances)


_DUCT_DESCRIPTION = (
    f'time_dependent pressure_acoustics_transient in a {_DUCT_LENGTH:g} m x {_DUCT_WIDTH:g} m air duct (rho {_RHO:g}, '
    f'c {_C:g}; sound-hard sides, rho c impedance ends). pulse_newmark (P2 at {_NEWMARK_ELEMENT:g} m, Newmark dt '
    f'{_NEWMARK_STEP:g} s) and pulse_explicit (P1 at {_EXPLICIT_ELEMENT:g} m, lumped central difference at 0.9 x the '
    f'Gershgorin CFL step): initial_pressure exp(-((x - {_PULSE_CENTRE:g}) / {_PULSE_SIGMA:g})^2) at rest against '
    "d'Alembert (g(x - c t) + g(x + c t)) / 2 at x = "
    f"{', '.join(f'{x:g}' for x in _PULSE_PROBES)} m over {_PULSE_DURATION:g} s (the halves leave through the "
    f'absorbing ends). piston_newmark: the outline of a rigid plug (x < {_PISTON_PLUG:g} m) with '
    f'vibrating_boundary velocity {_PISTON_VELOCITY:g} m/s x gaussian (width '
    f'{_PISTON_WIDTH:g} s, delay {_PISTON_DELAY:g} s), x_hi absorbing: p = rho c v(t - (x - plug) / c) at x = '
    f"{', '.join(f'{x:g}' for x in _PISTON_PROBES)} m over {_PISTON_DURATION:g} s. Max |p - p_exact| over every "
    f"sample within {_DUCT_TOLERANCE['pulse_newmark']:g} (Newmark) / {_DUCT_TOLERANCE['pulse_explicit']:g} "
    '(explicit) of the peak, and each run\'s acoustic_energy_balance residual (discrete energy change = load + held '
    f'work - impedance loss) within {_BALANCE_TOLERANCE:g}. A gpu variant repeats pulse_newmark. measured = error = '
    'the worst item in tolerance units, tolerance 1.')
_MONOPOLE_DESCRIPTION = (
    f'time_dependent axisymmetric pressure_acoustics_transient in air, (r, z) in [0, {_MONOPOLE_RADIUS:g}] x [0, '
    f'{_MONOPOLE_HEIGHT:g}] m (P2 at {_MONOPOLE_ELEMENT:g} m, Newmark dt {_MONOPOLE_STEP:g} s, rho c impedance on '
    f'x_hi / y_lo / y_hi): point_source on the axis at z = {_MONOPOLE_SOURCE[1]:g} m, Q = {_MONOPOLE_FLOW:g} m^3/s x '
    f'gaussian (width {_MONOPOLE_WIDTH:g} s, delay {_MONOPOLE_DELAY:g} s), against the free field rho Q\'(t - r / c) '
    f'/ (4 pi r) at three probes 0.1-0.11 m away over {_MONOPOLE_DURATION:g} s (before the first wall echo): max error within {_MONOPOLE_TOLERANCE:g} of each probe\'s peak (the ring-angle scaling of the point '
    f'load and the FEM near field), and the acoustic_energy_balance residual within {_BALANCE_TOLERANCE:g}. measured '
    '= error = the worst item in tolerance units, tolerance 1.')

TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='pressure_acoustics_transient_duct',
        label="Pressure acoustics transient: d'Alembert pulse and piston in an absorbing duct",
        description=_DUCT_DESCRIPTION,
        specs=lambda: {run: _duct_spec(run) for run in ('pulse_newmark', 'pulse_explicit', 'piston_newmark')},
        check=_check_duct, variants=_GPU_VARIANTS),
    SelfTestCase(
        name='pressure_acoustics_transient_monopole',
        label='Pressure acoustics transient: axisymmetric monopole pulse vs the free field',
        description=_MONOPOLE_DESCRIPTION, specs=lambda: {'monopole': _monopole_spec()}, check=_check_monopole),
)
