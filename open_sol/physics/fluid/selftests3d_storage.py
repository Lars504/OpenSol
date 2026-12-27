"""Self-tests of fluid_flow_3d's population storage and store modes: a Poiseuille start-up with fp16 populations
against its series, and a transient flow past a sphere between pressure faces run in one piece (macros written on the
last step only), tick by tick (a probe) and with fp16 populations; registered with SELFTEST_CASES_3D."""
import dataclasses
import math

import numpy as np

from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, solver_role
from ...model.spec import (DerivedValueSpec, FeatureSpec, GeometrySpec, MaterialSpec, SolverDefaultsSpec, SolverSpec,
                           StudySpec)
from .selftests3d import CELL, DENSITY, FLUID, PEAK_VELOCITY, RUN, VISCOSITY, box_model, channel_errors, liquid, volume

_LATTICE_STEP = 0.5 * CELL ** 2 / (3.0 * VISCOSITY / DENSITY)   # s, dt_lbm at relaxation_time 1 (1/6 us)

# start-up channel: H = 10 cells along y, walls on y, periodic x and z, force G from rest
_CHANNEL_CELLS = (4, 10, 4)
_HEIGHT = _CHANNEL_CELLS[1] * CELL                              # m
_GRADIENT = 8.0 * VISCOSITY * PEAK_VELOCITY / _HEIGHT ** 2      # N/m^3
_CHANNEL_DURATION = 240 * _LATTICE_STEP                         # s, ~4 decay times of the slowest mode
# the lattice error of the start-up (~2e-3) plus the storage noise: rounding to fp16 moves a population by <= 2^-11 of
# itself per step (rms ~2e-4), the velocity by ~7e-5 of itself (rms over the 10 links that carry one component), and the
# slowest mode remembers ~60 steps: ~5e-4 for independent roundings, ~4e-3 when every step rounds the same way
_CHANNEL_TOLERANCE = 2e-2

# flow past a sphere (Bouzidi walls) from a uniform start between two pressure faces; walls on y and z_hi, slip z_lo:
# every read of a stored population in the step and wall-force kernels
_BOX_CELLS = (20, 12, 12)
_SPHERE = {'cx': 9.3e-6, 'cy': 6.2e-6, 'cz': 5.6e-6, 'r': 3.3e-6}   # m
_PRESSURE_DROP = 6.0                                            # Pa
_START_VELOCITY = 2e-3                                          # m/s along x
_BOX_DURATION = 160 * _LATTICE_STEP                             # s
_SAME_TOLERANCE = 1e-6                                          # the same float32 arithmetic step by step
_HALF_TOLERANCE = 2e-2                                          # the noise estimate of _CHANNEL_TOLERANCE
_FORCE_NAME = 'drag'


def _transient(duration):
    return StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration})


def _with_half_storage(spec):
    spec.solvers = [SolverSpec('stepper_populations', 'explicit_kernels', {'precision': 'half_storage'})]
    spec.physics[0].solvers = {'stepper': 'stepper_populations'}
    return spec


def _require_precision(results, expected):
    """Raise unless summary 'solvers' records the stepper at the expected precision."""
    precision = solver_role(results, FLUID, 'stepper').get('precision')
    if precision != expected:
        raise ValueError(f"expected the stepper to run {expected}, summary 'solvers' records {precision!r}")


# ---- start-up channel ----
def _channel_specs():
    return {RUN: _with_half_storage(box_model(
        'Self-test: Poiseuille start-up, half_storage populations (3D flow)',
        tuple(count * CELL for count in _CHANNEL_CELLS),
        [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
         FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
         FeatureSpec('walls', 'wall', ['y_lo', 'y_hi']),
         FeatureSpec('drive', 'body_force', ['all'], {'f_x': _GRADIENT, 'f_y': 0.0, 'f_z': 0.0})],
        settings={'time_mode': 'transient'}, study=_transient(_CHANNEL_DURATION)))}


def _startup_profile(y):
    """Force-driven start-up from rest: the parabola minus the odd sine modes decaying as exp(-n^2 t / tau_v)."""
    decay_time = _HEIGHT ** 2 / (math.pi ** 2 * VISCOSITY / DENSITY)
    modes = sum(np.sin(n * math.pi * y / _HEIGHT) * math.exp(-n * n * _CHANNEL_DURATION / decay_time) / n ** 3
                for n in range(1, 40, 2))
    return (_GRADIENT / (2.0 * VISCOSITY) * y * (_HEIGHT - y)
            - 4.0 * _GRADIENT * _HEIGHT ** 2 / (VISCOSITY * math.pi ** 3) * modes)


def _check_channel(results_by_name):
    results = results_by_name[RUN]
    _require_precision(results, 'half_storage')
    errors, velocity_x = channel_errors(results, _startup_profile, PEAK_VELOCITY)
    middle = (np.arange(_CHANNEL_CELLS[1]) + 0.5) * CELL
    return {'measured': float(np.max(velocity_x)), 'expected': float(np.max(_startup_profile(middle))),
            'error': max(errors.values()), 'tolerance': _CHANNEL_TOLERANCE, 'details': {'errors': errors}}


# ---- flow past a sphere ----
def _sphere_spec(name, probe=False):
    features = [FeatureSpec('inlet', 'pressure', ['x_lo'], {'pressure': _PRESSURE_DROP}),
                FeatureSpec('outlet', 'pressure', ['x_hi'], {'pressure': 0.0}),
                FeatureSpec('walls', 'wall', ['y_lo', 'y_hi', 'z_hi']),
                FeatureSpec('free', 'slip_wall', ['z_lo']),
                FeatureSpec('start', 'initial_velocity', ['all'], {'u_x': _START_VELOCITY, 'u_y': 0.0, 'u_z': 0.0,
                                                                   'pressure': 0.0})]
    geometry = [GeometrySpec('sphere', 'sphere', dict(_SPHERE))]
    if probe:
        geometry.append(GeometrySpec('probe_point', 'point', {'x': 1.5e-6, 'y': 6.5e-6, 'z': 6.5e-6}))
        features.append(FeatureSpec('probe', 'flow_probe', ['probe_point'], {'component': 'u_x'}))
    spec = box_model(f'Self-test: transient flow past a sphere, {name} (3D flow)',
                     tuple(count * CELL for count in _BOX_CELLS), features,
                     materials=[liquid(), MaterialSpec('wall', properties={'viscosity': 0.0, 'rho': DENSITY},
                                                       selection=['sphere'])],
                     settings={'time_mode': 'transient'}, study=_transient(_BOX_DURATION))
    return dataclasses.replace(
        spec, geometry=geometry, solver_defaults=SolverDefaultsSpec(conformal_boundaries=True),
        derived_values=[DerivedValueSpec(_FORCE_NAME, 'fluid_solid_force_x', operation='expression')])


def _sphere_specs():
    return {'run': _sphere_spec('one run'), 'ticks': _sphere_spec('tick by tick', probe=True),
            'half_storage': _with_half_storage(_sphere_spec('half_storage'))}


def _check_sphere(results_by_name):
    """Every field of the tick-by-tick and fp16 runs against the float32 run in one piece, relative to the peak speed
    (velocities) or the pressure drop, and the force on the sphere relative to itself."""
    checks = SubChecks()
    reference = results_by_name['run']
    _require_precision(reference, 'single')
    _require_precision(results_by_name['half_storage'], 'half_storage')
    speed, _ = volume(reference, 'u_abs')
    peak = float(np.max(speed))
    checks.add_bound('flow_moves', peak, 0.5 * _START_VELOCITY, at_least=True)
    force = float(reference.summary()['derived'][_FORCE_NAME])
    for run, tolerance in (('ticks', _SAME_TOLERANCE), ('half_storage', _HALF_TOLERANCE)):
        results = results_by_name[run]
        for component in ('u_x', 'u_y', 'u_z', 'pressure'):
            values, _ = volume(results, component)
            expected, _ = volume(reference, component)
            scale = _PRESSURE_DROP if component == 'pressure' else peak
            checks.add_error(f'{run}_{component}', float(np.max(np.abs(values - expected))) / scale, tolerance)
        checks.add_relative(f'{run}_force', results.summary()['derived'][_FORCE_NAME], force, tolerance)
    return checks.result(peak_speed_m_per_s=peak, force_n=force)


STORAGE_3D_CASES = (
    SelfTestCase(
        name='fluid3d_half_storage_startup', label='3D flow: Poiseuille start-up with half-precision populations',
        description=('Transient fluid_flow_3d with fp16 populations (explicit_kernels stepper at precision '
                     f'half_storage) in a channel of {" x ".join(map(str, _CHANNEL_CELLS))} cells of '
                     f'{CELL * 1e6:g} um, periodic along x and z, no-slip walls on y, body force G along x from rest, '
                     '240 lattice steps. '
                     'Exact: u_x = G y (H - y) / (2 mu) - (4 G H^2 / (mu pi^3)) sum_odd n sin(n pi y / H) '
                     'exp(-n^2 t / tau_v) / n^3, u_y = u_z = 0. error = the largest component deviation / the steady '
                     f'peak; tolerance {_CHANNEL_TOLERANCE:g} (lattice error ~2e-3; fp16 rounding ~5e-4, ~4e-3 '
                     'when every step rounds the same way; a wrong storage scale is off by orders of magnitude). '
                     'The check raises unless the summary records the half_storage stepper.'),
        specs=_channel_specs, check=_check_channel, backends=('gpu',)),
    SelfTestCase(
        name='fluid3d_store_modes', label='3D flow: store modes and half-precision populations past a sphere',
        description=(f'Transient fluid_flow_3d past a sphere with interpolated walls in a box of '
                     f'{" x ".join(map(str, _BOX_CELLS))} cells between pressure faces on x (walls on y and z_hi, slip '
                     f'z_lo), started by a uniform initial_velocity, 160 lattice steps, three times: in one run (only '
                     'its last lattice step writes all macros, the others those next to the pressure faces), tick by '
                     'tick (a flow probe reads the fields after every step) and in one run with fp16 populations. '
                     'Sub-checks against the first run, velocities relative to its peak speed, pressure to the '
                     'pressure drop, the force on the sphere to itself: tick by tick within '
                     f'{_SAME_TOLERANCE:g} (the same arithmetic; a macro that a later step reads but nobody wrote '
                     f'shows here), half_storage within {_HALF_TOLERANCE:g} (rounding noise <= 2^-11 of each '
                     'population per step over the ~60 steps the slowest mode remembers).'),
        specs=_sphere_specs, check=_check_sphere, backends=('gpu',)),
)
