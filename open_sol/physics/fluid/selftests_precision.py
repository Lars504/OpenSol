"""Self-test of the double-precision lattice (explicit_kernels precision 'double') of laminar_flow and fluid_flow_3d:
two force-driven channels below the rounding floor of float32, and the phase sum of a falling drop; registered by
definition.register."""
import math

import numpy as np

from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import solver_role
from ...model.spec import (DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, SolverSpec,
                           StudySpec)

_FLUID = 'fluid'
_STEPPER_NODE = 'fp64_lattice'
# the solver reads float32 materials: viscosity 2^-10 Pa s and density 1024 kg/m^3 are exact there, so the closed
# parabola takes the very values of the run (the published velocity is float32 again: 6e-8 of itself at most)
_VISCOSITY = 2.0 ** -10            # Pa s
_DENSITY = 1024.0                  # kg/m^3
_CELL = 1e-6                       # m
_HEIGHT_CELLS = 16
_FORCE = 2.0 ** 17                 # N/m^3: peak velocity ~4.3 mm/s
_PEAK = _FORCE * (_HEIGHT_CELLS * _CELL) ** 2 / (8.0 * _VISCOSITY)
_CHANNEL_TOLERANCE = 3e-7          # of the peak; single precision misses it ten times over (2.5e-6 in 3D, 3.8e-6 in 2D)
_DROP_CELLS = 16
_DROP_RADIUS = 4.8                 # cells
_DROP_WIDTH = 4.0                  # interface_width [cells]
_DROP_CELL = 1e-4                  # m
_DROP_DT = 0.5 * _DROP_CELL ** 2 * _DENSITY / (3.0 * _VISCOSITY)   # s: relaxation_time 1 of the drop
_DROP_STEPS = 1000
_PHASE_TOLERANCE = 1e-7            # relative change of the phase sum: single drifts by ~6e-7 in these steps, double not
                                   # at all (the published phase is float32: ~3e-9 of the sum)


def _model(title, physics_type, size, cell, settings, features, study):
    """One fluid (and the lattice in float64) on a box of cubic or square cells."""
    spec = ModelSpec(
        title=title, domain=DomainSpec(**dict(zip(('size_x', 'size_y', 'size_z'), size))),
        materials=[MaterialSpec('liquid', properties={'viscosity': _VISCOSITY, 'rho': _DENSITY}, selection=['all'])],
        physics=[PhysicsSpec(_FLUID, physics_type, settings=settings, features=features)],
        mesh=MeshSpec(mode='uniform', dx=cell), study=study)
    spec.solvers = [SolverSpec(_STEPPER_NODE, 'explicit_kernels', {'precision': 'double'})]
    spec.physics[0].solvers = {'stepper': _STEPPER_NODE}
    return spec


def _periodic(axis):
    return FeatureSpec(f'periodic_{axis}', 'periodic', [f'{axis}_lo', f'{axis}_hi'])


def _specs():
    """'channel_2d', 'channel_3d': periodic channels; 'drop': a drop falling through a lighter fluid (2D)."""
    settings = {'relaxation_time': 2.0, 'tolerance': 1e-9}
    height = _HEIGHT_CELLS * _CELL
    channel = [_periodic('x'), FeatureSpec('walls', 'wall', ['y_lo', 'y_hi']),
               FeatureSpec('drive', 'body_force', ['all'], {'f_x': _FORCE})]
    centre = repr(0.5 * _DROP_CELLS * _DROP_CELL)
    distance = f'{_DROP_RADIUS * _DROP_CELL!r} - sqrt((x - {centre})**2 + (y - {centre})**2)'
    side = _DROP_CELLS * _DROP_CELL
    return {
        'channel_2d': _model('Self-test: Poiseuille channel in double precision (2D)', 'laminar_flow',
                             (4 * _CELL, height), _CELL, settings, channel, StudySpec(type=STATIONARY_STUDY)),
        'channel_3d': _model('Self-test: Poiseuille channel in double precision (3D)', 'fluid_flow_3d',
                             (2 * _CELL, height, 2 * _CELL), _CELL, settings, [*channel, _periodic('z')],
                             StudySpec(type=STATIONARY_STUDY)),
        'drop': _model('Self-test: phase sum of a falling drop in double precision', 'laminar_flow', (side, side),
                       _DROP_CELL,
                       {'time_mode': 'transient', 'multiphase': 'phase_field', 'interface_width': _DROP_WIDTH,
                        'surface_tension': 0.01 * _DENSITY * _DROP_CELL ** 3 / _DROP_DT ** 2, 'phase_mobility': 0.05,
                        'second_viscosity': 0.1 * _VISCOSITY, 'second_density': 0.1 * _DENSITY,
                        'gravity_y': -1e-5 * _DROP_CELL / _DROP_DT ** 2},
                       [_periodic('x'), FeatureSpec('fill', 'initial_phase', ['all'],
                                                    {'phase': f'0.5 + 0.5 * tanh(2 * ({distance}) / '
                                                              f'{_DROP_WIDTH * _DROP_CELL!r})'})],
                       StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _DROP_STEPS * _DROP_DT}))}


def _check(results_by_name):
    """Every run in double (raises otherwise); both channels against the parabola, the drop's phase sum against its
    start (the latter scaled to the channel tolerance)."""
    for name, results in results_by_name.items():
        precision = solver_role(results, _FLUID, 'stepper').get('precision')
        if precision != 'double':
            raise ValueError(f"{name}: expected the stepper to run double, summary 'solvers' records {precision!r}")
    y = (np.arange(_HEIGHT_CELLS) + 0.5) * _CELL
    parabola = _FORCE / (2.0 * _VISCOSITY) * y * (_HEIGHT_CELLS * _CELL - y)
    plane = np.asarray(results_by_name['channel_2d'].field(f'{_FLUID}.u_x').values, dtype=np.float64)
    space = np.asarray(results_by_name['channel_3d'].volume(f'{_FLUID}.u_x').values, dtype=np.float64)
    errors = {'channel_2d': float(np.max(np.abs(plane - parabola[None, :]))) / _PEAK,
              'channel_3d': float(np.max(np.abs(space - parabola[None, :, None]))) / _PEAK}
    phase = np.asarray(results_by_name['drop'].field(f'{_FLUID}.phase').values, dtype=np.float64)
    centres = np.arange(_DROP_CELLS) + 0.5 - 0.5 * _DROP_CELLS
    radius = np.hypot(centres[:, None], centres[None, :])
    start = float(np.sum(0.5 + 0.5 * np.tanh(2.0 * (_DROP_RADIUS - radius) / _DROP_WIDTH)))
    change = float(np.sum(phase)) / start - 1.0
    moved = float(np.max(np.abs(results_by_name['drop'].field(f'{_FLUID}.u_y').values)))
    if not moved > 0.0:
        raise ValueError('the drop does not move')
    errors['drop_phase_sum'] = abs(change) * _CHANNEL_TOLERANCE / _PHASE_TOLERANCE
    worst = max(errors.values())
    return {'measured': float(np.max(space)), 'expected': float(np.max(parabola)),
            'error': worst if math.isfinite(worst) else math.inf, 'tolerance': _CHANNEL_TOLERANCE,
            'details': {'errors': errors, 'phase_sum_change': change, 'drop_speed_m_per_s': moved}}


PRECISION_SELFTEST_CASES = (
    SelfTestCase(
        name='fluid_double_precision', label='Laminar, 3D and two-phase flow in double precision',
        description=(f'laminar_flow and fluid_flow_3d with the stepper at precision double: periodic channels '
                     f'{_HEIGHT_CELLS} cells high, driven by a body force, marched to a tolerance of 1e-9. Exact at '
                     'the cell centres: u_x = G y (H - y) / (2 mu). error = the largest deviation over the peak '
                     f'velocity, tolerance {_CHANNEL_TOLERANCE:g}: what the float32 output leaves (~6e-8); a lattice '
                     'in single precision is off by ~3e-6, whatever the tolerance. Third run: a drop falling for '
                     f'{_DROP_STEPS} lattice steps through a fluid of a tenth of its density on {_DROP_CELLS} x '
                     f'{_DROP_CELLS} cells keeps the sum of its phase to {_PHASE_TOLERANCE:g} (scaled to the same '
                     "tolerance; single ~6e-7). Raises unless summary 'solvers' records the precision double in every "
                     'run.'),
        specs=_specs, check=_check),
)
