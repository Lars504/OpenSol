"""Self-tests of the shell's dynamics at large deflection (shell_large_dynamics; definition_shell registers them): the
free nonlinear vibration of a strip, small amplitudes against the linear dynamics, a snap-through under a load beyond
the limit point."""
import math

import numpy as np

from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec, StudySpec
from .selftests_load_path import (_ARCH, _ARCH_HEIGHT, _ARCH_LOAD, _ARCH_THICKNESS, _ARCH_WAVE, _PHYSICS, _RHO,
                                  _ROOF_LOAD, _YOUNGS, _arch_pressure, _roof_shell, _shell_spec)

_LENGTH, _WIDTH = _ARCH
_POINTS = {'centre': (0.5 * _LENGTH, 0.0)}
_SINE = f'sin({_ARCH_WAVE!r}*x)'
_AREA_MASS = _RHO * _ARCH_THICKNESS


def _march(steps, time_step):
    return StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': steps * time_step})


def _hinged(*features):
    return [FeatureSpec('hinges', 'pinned', ['x_lo', 'x_hi']),
            FeatureSpec('width', 'constraint', ['y_lo', 'y_hi'], {'u_y': True, 'theta_x': True, 'theta_z': True}),
            FeatureSpec('u', 'shell_probe', ['centre'], {'component': 'u_z'}), *features]


# ---- shell_large_vibration
# 'free', 'free_fine': a flat strip hinged at both ends that starts with the velocity V sin(k x), k = pi / L. Its
# deflection stays a sine of amplitude a (no in-plane inertia, no shear strain): the undamped Duffing oscillator
#     a'' + w^2 a + g a^3 = 0,  w^2 = E h^2 k^4 / (12 rho),  g = E k^4 / (4 rho),
# with half a period 2 K(m) / sqrt(w^2 + g A^2), m = g A^2 / (2 (w^2 + g A^2)), A its largest value (V^2 = w^2 A^2 +
# g A^4 / 2). A = 1.5 h: the period is less than half the linear one. Neglected: rotary inertia and shear strain (3e-4),
# the axial wave, the flat pieces ((k L / 16)^2 / 12 = 3e-3 at most), the time step ((2 pi / 40)^2 / 12 = 2e-3).
# Energy of Newmark: per step the work of the spring force is taken by the trapezoidal rule, so on the way from 0 to A
# the sum lacks (dt^2 / 12) int f''(a) a'^2 da, f = w^2 a + g a^3: per mass
#     loss = (g dt^2 / 2) (w^2 A^4 / 4 + g A^6 / 6),
# 0.9 % of V^2 / 2 at 40 steps per period, a quarter at 80, given back on the way to 0. The start is the energy of the
# nodal velocities V sin(k x) between which the mesh interpolates, 1.6e-3 below that of the sine.
# 'small', 'small_linear': the roof of two joined strips under a sudden ridge load 1e-7 of its strength, damped, by
# generalized_alpha: the linear shell's motion and reactions.
_AMPLITUDE = 1.5 * _ARCH_THICKNESS
_STEPS = 40                     # per period
_PERIOD_TOLERANCE = 1e-2
_LOSS_TOLERANCE = 0.1            # of the loss: the next order of dt and the errors of the period
_SMALL_TOLERANCE = 1e-5
_LINEAR = _YOUNGS * _ARCH_THICKNESS ** 2 * _ARCH_WAVE ** 4 / (12.0 * _RHO)       # w^2
_CUBIC = _YOUNGS * _ARCH_WAVE ** 4 / (4.0 * _RHO)                               # g


def _duffing_period() -> float:
    from scipy.special import ellipk
    total = _LINEAR + _CUBIC * _AMPLITUDE ** 2
    return 4.0 * float(ellipk(_CUBIC * _AMPLITUDE ** 2 / (2.0 * total))) / math.sqrt(total)


def _vibration_specs():
    speed = math.sqrt(_LINEAR * _AMPLITUDE ** 2 + 0.5 * _CUBIC * _AMPLITUDE ** 4)
    period = _duffing_period()

    def free(steps):
        features = _hinged(FeatureSpec('kick', 'initial_values', ['all'], params={'v_z': f'{speed!r}*{_SINE}'}),
                           FeatureSpec('energy', 'energy_monitor', params={'quantity': 'total_energy'}))
        return _shell_spec('free vibration', _ARCH, 16, _ARCH_THICKNESS, features,
                           _march(int(0.6 * steps), period / steps),
                           {'time_integration': 'newmark', 'time_step': period / steps, 'newton_tolerance': 1e-8},
                           _POINTS)

    def small(large):
        return _roof_shell(_march(12, 1e-4), [], 1e-7 * _ROOF_LOAD, large_deflection=large, newton_tolerance=1e-10,
                           time_integration='generalized_alpha', time_step=1e-4, rho_infinity=0.6, rayleigh_alpha=50.0,
                           rayleigh_beta=1e-5)
    return {'free': free(_STEPS), 'free_fine': free(2 * _STEPS), 'small': small(True), 'small_linear': small(False)}


def _series(results, name):
    series = results.result(_PHYSICS, name)
    return np.asarray(series['t'], dtype=np.float64), np.asarray(series['values'], dtype=np.float64)


def _check_vibration(results_by_name):
    checks = SubChecks()
    speed = _LINEAR * _AMPLITUDE ** 2 + 0.5 * _CUBIC * _AMPLITUDE ** 4
    kinetic = 0.25 * _AREA_MASS * speed * _LENGTH * _WIDTH
    for name, steps in (('free', _STEPS), ('free_fine', 2 * _STEPS)):
        times, deflection = _series(results_by_name[name], 'u')
        back = int(np.flatnonzero((deflection[:-1] > 0.0) & (deflection[1:] <= 0.0))[0])
        crossing = times[back] + (times[back + 1] - times[back]) * deflection[back] / (deflection[back]
                                                                                       - deflection[back + 1])
        checks.add_relative(f'{name}: half a period', crossing, 0.5 * _duffing_period(), _PERIOD_TOLERANCE)
        checks.add_relative(f'{name}: amplitude', deflection.max(), _AMPLITUDE, _PERIOD_TOLERANCE)
        _, energy = _series(results_by_name[name], 'energy')
        solver = results_by_name[name].session.physics[_PHYSICS]
        kick = np.zeros(solver.n_dofs)
        kick[2::6] = math.sqrt(speed) * np.sin(_ARCH_WAVE * solver.domain.mesh.points[:, 0])
        kick[solver.held | solver._unused] = 0.0
        start = 0.5 * float(kick @ (solver.mass @ kick))
        checks.add_relative(f'{name}: energy of the kick', start, kinetic, _PERIOD_TOLERANCE)
        loss = (0.5 * _CUBIC * (_duffing_period() / steps) ** 2
                * (0.25 * _LINEAR * _AMPLITUDE ** 4 + _CUBIC * _AMPLITUDE ** 6 / 6.0)) / (0.5 * speed)
        checks.add_relative(f'{name}: energy lost at the peak', 1.0 - energy.min() / start, loss, _LOSS_TOLERANCE)
        checks.add_error(f'{name}: energy not gained', max(energy.max() / start - 1.0, 0.0), _LOSS_TOLERANCE * loss)
    large, linear = (results_by_name[name].session.physics[_PHYSICS] for name in ('small', 'small_linear'))
    checks.add('small: joined at matching nodes', large._ties is None and large._seam_nodes.size > 0)
    for name in ('_u', '_v', '_a', '_reaction'):
        values, reference = getattr(large, name), getattr(linear, name)
        checks.add_error(f'small: {name[1:]}', float(np.abs(values - reference).max() / np.abs(reference).max()),
                         _SMALL_TOLERANCE)
    energies = [solver.energies() for solver in (large, linear)]
    for name in ('kinetic_energy', 'strain_energy'):
        checks.add_relative(f'small: {name}', energies[0][name], energies[1][name], _SMALL_TOLERANCE)
    return checks.result()


# ---- shell_dynamic_snap: the shallow arch of shell_snap_through under 1.5 x its limit load, applied at once, with mass
# damping: it snaps through and comes to rest on the far branch, whose height a solves the arch equation. 'snap' with
# 20 steps per period of small vibrations there, 'long' with steps of two periods, which are cut while the arch
# softens. Rest is reached to exp(-alpha t / 2) = 3e-4, with the long steps to rho_infinity^12 = 2e-4.
_SNAP_TOLERANCE = 1e-2


def _snapped_height() -> float:
    bending, stretching = _ARCH_THICKNESS ** 3 / 12.0, _ARCH_THICKNESS / 4.0
    roots = np.roots([-stretching, 0.0, stretching * _ARCH_HEIGHT ** 2 - bending,
                      bending * _ARCH_HEIGHT - _ARCH_LOAD / (_YOUNGS * _ARCH_WAVE ** 4)])
    return float(roots[np.abs(roots.imag) < 1e-12].real.min())


def _snap_specs():
    height = _snapped_height()
    stiffness = -(_arch_pressure(height + 1e-7) - _arch_pressure(height - 1e-7)) / 2e-7
    rate = math.sqrt(stiffness / _AREA_MASS)
    period = 2.0 * math.pi / rate

    def spec(steps, time_step):
        features = _hinged(FeatureSpec('push', 'pressure', ['all'], {'pressure': f'{-_ARCH_LOAD!r}*{_SINE}'}))
        return _shell_spec('snap-through', _ARCH, 16, _ARCH_THICKNESS, features, _march(steps, time_step), {
            'surface': 'explicit', 'surface_height': f'{_ARCH_HEIGHT!r}*{_SINE}', 'time_integration':
            'generalized_alpha', 'rho_infinity': 0.5, 'time_step': time_step, 'rayleigh_alpha': 0.64 * rate}, _POINTS)
    return {'snap': spec(80, period / 20.0), 'long': spec(12, 2.0 * period)}


def _check_snap(results_by_name):
    checks = SubChecks()
    expected = _snapped_height() - _ARCH_HEIGHT
    total = 2.0 / _ARCH_WAVE * _WIDTH * _ARCH_LOAD
    for name in ('snap', 'long'):
        solver = results_by_name[name].session.physics[_PHYSICS]
        checks.add_relative(f'{name}: at rest beyond the limit', _series(results_by_name[name], 'u')[1][-1], expected,
                            _SNAP_TOLERANCE)
        checks.add_relative(f'{name}: reactions', solver.reaction(solver.supports[0])[2], total, _SNAP_TOLERANCE)
        checks.add(f'{name}: cuts', (solver._newton.n_cuts > 0) == (name == 'long'),
                   (solver._newton.n_cuts, solver._newton.n_iterations, solver._newton.n_factorizations))
    # the first long step from rest without halvings (solver of 'long')
    newton, stepper = solver._newton, solver._large_dynamics
    newton.max_cuts, rest = 0, np.zeros(solver.n_dofs)
    message = ''
    try:
        stepper.advance(stepper.initial_state(rest, rest, *solver._large_loads(0.0)), solver._large_loads, 0.0,
                        stepper._dt)
    except RuntimeError as exc:
        message = str(exc)
    checks.add('a step that may not be cut is refused', 'did not converge' in message and 'time_step' in message,
               message)
    return checks.result()


SHELL_DYNAMICS_CASES = (
    SelfTestCase(
        name='shell_large_vibration',
        label='Shell: free vibration at large deflection',
        description=('A hinged strip kicked to 1.5 thicknesses: half a period and amplitude against the Duffing '
                     f'oscillator ({_PERIOD_TOLERANCE:g}), the energy error of Newmark at two time steps '
                     f'against its closed form ({_LOSS_TOLERANCE:g}); a roof of two joined strips at a small load '
                     f'moves as the linear shell ({_SMALL_TOLERANCE:g}). error = number of failed sub-checks, '
                     'tolerance 0.'),
        specs=_vibration_specs, check=_check_vibration),
    SelfTestCase(
        name='shell_dynamic_snap',
        label='Shell: snap-through in time',
        description=('A shallow arch under 1.5 times its limit load, applied at once, snaps through and comes to rest '
                     f'on the far branch of the static solution ({_SNAP_TOLERANCE:g}), also with steps so long that '
                     'they are cut, and refused where no cut is allowed. error = number of failed '
                     'sub-checks, tolerance 0.'),
        specs=_snap_specs, check=_check_snap),
)
