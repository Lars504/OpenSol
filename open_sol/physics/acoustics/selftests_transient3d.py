"""Self-tests of pressure_acoustics_transient on tetrahedra: the 1D duct of selftests_transient one element wide in y
and z (d'Alembert halves of an initial Gaussian, Newmark P2 and explicit lumped P1; a piston pulse p = rho c v(t - x /
c)) and a monopole pulse in an octant (three sound-hard symmetry planes through the source, rho c impedance on the far
faces) against the free field 8 rho Q'(t - r / c) / (4 pi r) before any wall echo; every run also judges its
acoustic_energy_balance record. CPU backend."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import normalized_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests_transient import (_BALANCE_TOLERANCE, _C, _DUCT_LENGTH, _DUCT_TOLERANCE, _EXPLICIT_ELEMENT,
                                  _EXPLICIT_STEP_BOUND, _NEWMARK_ELEMENT, _NEWMARK_STEP, _PISTON_DELAY,
                                  _PISTON_DURATION, _PISTON_PROBES, _PISTON_VELOCITY, _PISTON_WIDTH, _PULSE_CENTRE,
                                  _PULSE_DURATION, _PULSE_PROBES, _PULSE_SIGMA, _RHO, PHYSICS, TYPE_NAME,
                                  _balance_residual, _duct_expected, _gaussian, _probe_error, _series)

_DUCT_RUNS = ('pulse_newmark', 'pulse_explicit', 'piston_newmark')

# ---- 2. octant monopole: [0, _OCTANT]^3, sound hard on x_lo / y_lo / z_lo (the symmetry planes through the corner
# source), rho c impedance on x_hi / y_hi / z_hi; the corner source's flow Q enters one eighth of space, so the field is
# the free field of 8 Q: p = 8 rho Q'(t - r / c) / (4 pi r) until the first far-face echo (the probes' image paths are
# >= 0.25 m longer: after the pulse has passed). P1 explicit (the cheap 3D run: ~70k dofs, ~250 steps) ----
_OCTANT = 0.2                # m
_MONOPOLE_PROBES = ((0.1, 0.0, 0.0), (0.06, 0.06, 0.04), (0.05, 0.03, 0.07))   # m: 0.1, 0.094, 0.091 from the source
_MONOPOLE_FLOW = 2e-5        # m^3/s (peak 8 rho Q' / (4 pi 0.1 m) ~ 1 Pa)
_MONOPOLE_WIDTH = 1e-4       # s (c w = 3.4 cm = 7 elements)
_MONOPOLE_DELAY = 4e-4       # s
_MONOPOLE_DURATION = 1.0e-3  # s: the pulse has passed every probe (0.4 + 0.29 + 0.3 ms), no echo yet (>= 1.1 ms)
_MONOPOLE_ELEMENT = 0.005    # m, P1 lumped (CFL step set by the mesh)
_MONOPOLE_IMAGES = 8.0       # the octant's mirror images of the corner source
_MONOPOLE_TOLERANCE = 7e-2   # of each probe's peak: the P1 lumped discretisation error, measured 4.5 - 5.3 % (peaks
                             # 4 % high, arrival times within dt / 6) and second order in h (2.9 - 3.5 % at 4 mm)


def _probe_geometry(points):
    """(point geometry, pressure_probe features) of (x, y, z) tuples."""
    geometry, features = [], []
    for index, (x, y, z) in enumerate(points):
        geometry.append(GeometrySpec(f'p{index}', 'point', {'x': x, 'y': y, 'z': z}))
        features.append(FeatureSpec(f'probe{index}', 'pressure_probe', [f'p{index}']))
    return geometry, features


def _model(title, size, geometry, features, element, settings, duration):
    """One pressure_acoustics_transient physics in air on builtin tetrahedra of a size = (x, y, z) box."""
    size_x, size_y, size_z = size
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size_x, size_y=size_y, size_z=size_z), geometry=list(geometry),
        materials=[MaterialSpec('air', properties={'rho': _RHO, 'sound_speed': _C}, selection=['all'])],
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=dict(settings), features=list(features))],
        meshes=[MeshSpec(name='fluid', kind=TETRAHEDRON_MESH, mode='uniform', dx=element, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration},
                        stored_fields=[f'{PHYSICS}.p']))


def _duct_spec(run):
    """The selftests_transient duct, one element wide in y and z (a 1D field: the Kuhn cells reduce it exactly)."""
    explicit = run == 'pulse_explicit'
    width = _EXPLICIT_ELEMENT if explicit else _NEWMARK_ELEMENT
    middle = 0.5 * width
    absorbing = [FeatureSpec('absorbing', 'impedance', ['x_lo', 'x_hi'] if run != 'piston_newmark' else ['x_hi'])]
    if run == 'piston_newmark':
        geometry, probes = _probe_geometry([(x, middle, middle) for x in _PISTON_PROBES])
        drive = [FeatureSpec('piston', 'vibrating_boundary', ['x_lo'], {
            'quantity': 'velocity', 'signal': 'gaussian_pulse', 'amplitude': _PISTON_VELOCITY,
            'width': _PISTON_WIDTH, 'delay': _PISTON_DELAY})]
        duration = _PISTON_DURATION
    else:
        geometry, probes = _probe_geometry([(x, middle, middle) for x in _PULSE_PROBES])
        drive = [FeatureSpec('pulse', 'initial_pressure', ['all'], {
            'pressure': f'exp(-((x - {_PULSE_CENTRE!r}) / {_PULSE_SIGMA!r})**2)'})]
        duration = _PULSE_DURATION
    settings = {'discretization': 'linear' if explicit else 'quadratic',
                'scheme': 'explicit' if explicit else 'newmark',
                'time_step': _EXPLICIT_STEP_BOUND if explicit else _NEWMARK_STEP}
    return _model(f'Self-test: transient duct on tetrahedra ({run})', (_DUCT_LENGTH, width, width), geometry,
                  drive + absorbing + probes, width, settings, duration)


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


def _monopole_spec():
    geometry, probes = _probe_geometry(_MONOPOLE_PROBES)
    geometry.append(GeometrySpec('source', 'point', {'x': 0.0, 'y': 0.0, 'z': 0.0}))
    features = [FeatureSpec('monopole', 'point_source', ['source'], {
                    'signal': 'gaussian_pulse', 'amplitude': _MONOPOLE_FLOW, 'width': _MONOPOLE_WIDTH,
                    'delay': _MONOPOLE_DELAY}),
                FeatureSpec('absorbing', 'impedance', ['x_hi', 'y_hi', 'z_hi'])] + probes
    settings = {'discretization': 'linear', 'scheme': 'explicit', 'time_step': _EXPLICIT_STEP_BOUND}
    return _model('Self-test: transient octant monopole on tetrahedra', (_OCTANT, _OCTANT, _OCTANT), geometry,
                  features, _MONOPOLE_ELEMENT, settings, _MONOPOLE_DURATION)


def _monopole_expected(point, times):
    distance = math.sqrt(sum(value * value for value in point))
    retarded = times - distance / _C - _MONOPOLE_DELAY
    rate = -2.0 * retarded / _MONOPOLE_WIDTH ** 2 * _MONOPOLE_FLOW * _gaussian(retarded / _MONOPOLE_WIDTH)
    return _MONOPOLE_IMAGES * _RHO * rate / (4.0 * math.pi * distance)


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
    f'time_dependent pressure_acoustics_transient on builtin tetrahedra in a {_DUCT_LENGTH:g} m air duct (rho '
    f'{_RHO:g}, c {_C:g}) one element wide in y and z (sound-hard sides, rho c impedance ends): the runs of '
    f"pressure_acoustics_transient_duct. pulse_newmark (P2 at {_NEWMARK_ELEMENT:g} m, Newmark dt {_NEWMARK_STEP:g} s) "
    f'and pulse_explicit (P1 at {_EXPLICIT_ELEMENT:g} m, lumped central difference at 0.9 x the Gershgorin CFL step): '
    f"initial_pressure exp(-((x - {_PULSE_CENTRE:g}) / {_PULSE_SIGMA:g})^2) at rest against d'Alembert at x = "
    f"{', '.join(f'{x:g}' for x in _PULSE_PROBES)} m; piston_newmark: x_lo vibrating_boundary velocity "
    f'{_PISTON_VELOCITY:g} m/s x gaussian, p = rho c v(t - x / c) at x = '
    f"{', '.join(f'{x:g}' for x in _PISTON_PROBES)} m. Max |p - p_exact| within "
    f"{_DUCT_TOLERANCE['pulse_newmark']:g} (Newmark) / {_DUCT_TOLERANCE['pulse_explicit']:g} (explicit) of the peak, "
    f'and each run\'s acoustic_energy_balance residual within {_BALANCE_TOLERANCE:g}. measured = error = the worst item '
    'in tolerance units, tolerance 1.')
_MONOPOLE_DESCRIPTION = (
    f'time_dependent pressure_acoustics_transient in air on builtin tetrahedra, the octant [0, {_OCTANT:g}]^3 m (P1 at '
    f'{_MONOPOLE_ELEMENT:g} m, lumped explicit at 0.9 x the CFL step; sound hard on x_lo / y_lo / z_lo, rho c '
    f'impedance on x_hi / y_hi / z_hi): point_source at the corner, Q = {_MONOPOLE_FLOW:g} m^3/s x gaussian (width '
    f'{_MONOPOLE_WIDTH:g} s, delay {_MONOPOLE_DELAY:g} s), against 8 rho Q\'(t - r / c) / (4 pi r) (the free field of the '
    f'eight mirror images) at three probes 0.09-0.1 m away over {_MONOPOLE_DURATION:g} s (before any far-face echo): '
    f'max error within {_MONOPOLE_TOLERANCE:g} of each probe\'s peak (the P1 lumped discretisation error, 4.5 - 5.3 % '
    'at 5 mm with the source timing exact to dt / 6, second order in h: 2.9 - 3.5 % at 4 mm), and the '
    'acoustic_energy_balance residual within '
    f'{_BALANCE_TOLERANCE:g}. measured = error = the worst item in tolerance units, tolerance 1.')

TRANSIENT_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='pressure_acoustics_transient_duct_3d',
        label="Pressure acoustics transient on tetrahedra: d'Alembert pulse and piston in an absorbing duct",
        description=_DUCT_DESCRIPTION, specs=lambda: {run: _duct_spec(run) for run in _DUCT_RUNS},
        check=_check_duct),
    SelfTestCase(
        name='pressure_acoustics_transient_monopole_3d',
        label='Pressure acoustics transient on tetrahedra: octant monopole pulse vs the free field',
        description=_MONOPOLE_DESCRIPTION, specs=lambda: {'monopole': _monopole_spec()}, check=_check_monopole,
        heavy=True),
)
