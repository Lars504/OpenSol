"""Self-tests of displacement_current in the transient magnetic types (displacement.py time-domain helpers, shared by
magnetic_fields_transient and magnetic_fields_transient_3d): the rate-state weights on a quadratic A(t) over variable
steps (no model run), a lossy-dielectric (ferrite) slab of magnetic_fields_transient driven by a sine external field
whose periodic steady state matches the AC phasor of magnetic_fields_ac's displacement-current slab (selftests_ac_fem;
registered by definition_transient), and the ferrite slab of magnetic_ac_3d_displacement_slab in
magnetic_fields_transient_3d against that AC 3D run on the same mesh (TRANSIENT_DISPLACEMENT_3D_CASES, registered by
definition_transient3d)."""
import cmath
import math

import numpy as np

from ...core.constants import EPS0, MU0, TRIANGLE_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, last_value
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from . import selftests_ac_fem3d as ac_3d
from . import selftests_transient3d as transient_3d
from .selftests_ac import _DIELECTRIC_FREQUENCY, _FERRITE_EPS, _FERRITE_MU, _FERRITE_SIGMA
from .selftests_transient3d_fields import _harmonic_feature, _phase_error

_TYPE_NAME = 'magnetic_fields_transient'   # = definition_transient.MAGNETIC_TRANSIENT_TYPE_NAME (not imported)
_PHYSICS = 'magnetic'

# ---- magnetic_transient_displacement_weights (no model run) ----
# A(t) = a + b t + c t^2 per component over variable steps: step 1 backward Euler from the exact state, then BDF2. BDF2
# reproduces dA/dt of a quadratic exactly, so from the second step on the rate R_n+1 is exact and, once both rates of
# its history are BDF2 rates (step 4 on), so is d2A/dt2 = 2 c; backward Euler gives the variable-step second difference
# (A_n+1 - A_n - dt R_n) / dt^2 with R_n alone (a restart needs no R_n-1)
_WEIGHT_TIMES = (0.0, 1.0e-3, 2.5e-3, 3.0e-3, 4.6e-3, 5.1e-3)   # s, uneven steps
_WEIGHT_COEFFICIENTS = ((0.3, -1.2, 0.7), (2.0, 0.5, -1.0), (1.5, -250.0, 4.0e3))   # (a, b, c) per component
_WEIGHT_MASS = ((2.0, 0.5, 0.0), (0.5, 3.0, 0.2), (0.0, 0.2, 1.0))   # an SPD stand-in for M_eps
# relative to the largest reference component: float64 round-off of the divided differences, (c0 / dt)^2 |A| / |2 c|
# <= 1e4 in the load identity
_WEIGHT_TOLERANCE = 1e-9


def _check_weights(results_by_name):
    """The displacement helpers (rate_history, displacement_load, acceleration, electric_energy) with
    core.time_stepping.bdf_coefficients along _WEIGHT_TIMES, the rate state pushed in lockstep with A as the solvers
    do: exact BDF2 rates from step 2, exact d2A/dt2 = 2 c from step 4, the backward-Euler second difference, the step
    load identity M d2A/dt2 = (c0 / dt)^2 M A_n+1 - displacement_load, the electric energy R . M R / 2, and a BDF2 step
    without R_n-1 refused (RuntimeError)."""
    from ...core.time_stepping import bdf_coefficients
    from .displacement import acceleration, displacement_load, electric_energy, rate_history
    a, b, c = (np.array(row) for row in zip(*_WEIGHT_COEFFICIENTS))
    mass = np.array(_WEIGHT_MASS)

    def potential(t):
        return a + b * t + c * t * t

    def exact_rate(t):
        return b + 2.0 * c * t

    def relative(value, reference):
        return float(np.max(np.abs(value - reference)) / max(float(np.max(np.abs(reference))), 1e-300))

    checks = SubChecks()
    times = _WEIGHT_TIMES
    values, previous = potential(times[0]), None
    rate, previous_rate = exact_rate(times[0]), None
    dt_previous = None
    for step in range(1, len(times)):
        dt = times[step] - times[step - 1]
        c0, weight, weight_previous = bdf_coefficients(dt, dt_previous, 'bdf2')
        scale = c0 / dt
        history = weight * values + (weight_previous * previous if weight_previous else 0.0)
        rates = rate_history(weight, weight_previous, rate, previous_rate, f'step {step}')
        new_values = potential(times[step])
        new_rate = scale * new_values - history / dt
        step_acceleration = acceleration(new_rate, scale, dt, rates)
        load = displacement_load(mass, scale, dt, history, rates)
        checks.add_error(f'step{step}_load_identity',
                         relative(mass @ step_acceleration, scale * scale * (mass @ new_values) - load),
                         _WEIGHT_TOLERANCE)
        if step == 1:   # backward Euler: the variable-step second difference from R_n alone
            checks.add_error('step1_second_difference', relative(
                step_acceleration, (new_values - values - dt * rate) / (dt * dt)), _WEIGHT_TOLERANCE)
        else:
            checks.add_error(f'step{step}_rate', relative(new_rate, exact_rate(times[step])), _WEIGHT_TOLERANCE)
        if step >= 4:
            checks.add_error(f'step{step}_acceleration', relative(step_acceleration, 2.0 * c), _WEIGHT_TOLERANCE)
        checks.add_error(f'step{step}_electric_energy', abs(electric_energy(mass, new_rate)
                                                           - 0.5 * float(new_rate @ mass @ new_rate))
                         / (0.5 * float(new_rate @ mass @ new_rate)), _WEIGHT_TOLERANCE)
        previous, values = values, new_values
        previous_rate, rate = rate, new_rate
        dt_previous = dt
    checks.add_raises('bdf2_without_previous_rate', lambda: rate_history(1.5, 2.0, rate, None, 'refusal'),
                      RuntimeError)
    return checks.result()


# ---- magnetic_transient_displacement_slab ----
# The ferrite of magnet_ac_fem_displacement_slab (omega eps0 eps_r / sigma ~ 2.2 at its frequency: gamma ~ (1301 +
# 6069j) 1/m) fills a 1D cut 0 < x < L (symmetry on the y faces); external_field B_y = B0 sin(omega t) holds A = -B0 x
# on x_lo / x_hi, so the phasor (sine convention) is A = -B0 L sinh(gamma x) / sinh(gamma L), gamma^2 = j omega mu
# (sigma + j omega eps0 eps_r). Every free mode decays as exp(-sigma t / (2 eps)) (2.8e7 1/s: x 0.24 per period), so
# after 6 periods the start-up transient is ~2e-4 of the response; the last closed harmonic window (6 T .. 7 T) gives
# the fundamental. Errors: BDF2 at 200 steps per period shifts s by ~(omega dt)^2 / 3 = 3.3e-4, P1 at 10 um gamma by
# (gamma h)^2 / 24 = 1.6e-4; |gamma L| ~ 6.2 turns them into ~3e-3 of A
_SLAB_WINDOW = (1e-3, 2e-5)                  # m
_SLAB_ELEMENT = 1e-5                         # m
_SLAB_FIELD = 1e-3                           # T, amplitude of the applied B_y (sine)
_SLAB_STEPS_PER_PERIOD, _SLAB_PERIODS = 200, 7.05
_SLAB_PROBES = {'A_quarter': 0.25e-3, 'A_half': 0.5e-3, 'A_three_quarters': 0.75e-3}   # m (nodes at y = 10 um)
_SLAB_TOLERANCE = 1e-2                       # relative complex amplitude per probe
_SLAB_BALANCE_TOLERANCE = 1e-8               # energy_balance_error / eddy_energy: a linear solve per step
_BALANCE_VALUE, _EDDY_ENERGY_VALUE, _ELECTRIC_VALUE = 'E_balance', 'E_eddy', 'W_electric'


def _scalar_value(name, scalar):
    return DerivedValueSpec(name, f'{_PHYSICS}_{scalar}', [], GLOBAL_DERIVED_OPERATION)


def _slab_spec():
    """The ferrite window with displacement_current, BDF2, the A_z probes and a harmonic_analysis of their series."""
    x_size, y_size = _SLAB_WINDOW
    geometry = [GeometrySpec('slab', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': x_size, 'y1': y_size})]
    geometry += [GeometrySpec(f'{name}_point', 'point', {'x': x, 'y': 0.5 * y_size})
                 for name, x in _SLAB_PROBES.items()]
    features = [FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': 0.0, 'B_y': _SLAB_FIELD, 'waveform': 'sine', 'frequency': _DIELECTRIC_FREQUENCY}),
                FeatureSpec('cut', 'symmetry', ['y_lo', 'y_hi'])]
    features += [FeatureSpec(name, 'probe', [f'{name}_point'], {'component': 'A_z'}) for name in _SLAB_PROBES]
    features.append(FeatureSpec('harmonics', 'harmonic_analysis', [],
                                {'period': 0.0, 'n_harmonics': 2, 'field': 'B_y'}))
    period = 1.0 / _DIELECTRIC_FREQUENCY
    return ModelSpec(
        title='Transient magnetics: lossy-dielectric slab with displacement current',
        domain=DomainSpec(size_x=x_size, size_y=y_size), geometry=geometry,
        materials=[MaterialSpec('ferrite', properties={'sigma_dc': _FERRITE_SIGMA, 'eps_dc': _FERRITE_EPS,
                                                       'mu_dc': _FERRITE_MU}, selection=['slab'])],
        physics=[PhysicsSpec(_PHYSICS, _TYPE_NAME, features=features,
                             settings={'time_step': period / _SLAB_STEPS_PER_PERIOD, 'time_scheme': 'bdf2',
                                       'displacement_current': True})],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_SLAB_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _SLAB_PERIODS * period}),
        derived_values=[_scalar_value(_BALANCE_VALUE, 'energy_balance_error'),
                        _scalar_value(_EDDY_ENERGY_VALUE, 'eddy_energy'),
                        _scalar_value(_ELECTRIC_VALUE, 'electric_energy')])


def _slab_phasor(x) -> complex:
    """A_z phasor (sine convention) at x: -B0 L sinh(gamma x) / sinh(gamma L) with the float32 material constants."""
    omega = 2.0 * math.pi * _DIELECTRIC_FREQUENCY
    sigma, permittivity = float32_value(_FERRITE_SIGMA), EPS0 * float32_value(_FERRITE_EPS)
    gamma = cmath.sqrt(1j * omega * MU0 * float32_value(_FERRITE_MU) * (sigma + 1j * omega * permittivity))
    length = _SLAB_WINDOW[0]
    return -_SLAB_FIELD * length * cmath.sinh(gamma * x) / cmath.sinh(gamma * length)


def _check_slab(results_by_name):
    """Per probe the fundamental of its A_z series (harmonic_analysis, last closed window) against _slab_phasor; the
    energy balance with electric_energy as a term; electric_energy > 0."""
    results = results_by_name['slab']
    series = results.result(_PHYSICS, 'harmonics')['series']
    checks = SubChecks()
    for name, x in _SLAB_PROBES.items():
        expected = _slab_phasor(x)
        amplitude = float(series[f'{name}_amplitude'][1])
        phase = float(series[f'{name}_phase'][1])
        measured = amplitude * cmath.exp(1j * math.radians(phase))
        checks.add_error(f'{name}_fundamental', abs(measured - expected) / abs(expected), _SLAB_TOLERANCE,
                         amplitude=amplitude, expected_amplitude=abs(expected), phase_deg=phase,
                         expected_phase_deg=math.degrees(cmath.phase(expected)))
    derived = results.summary()['derived']
    checks.add_error('energy_balance', abs(float(derived[_BALANCE_VALUE])) / abs(float(derived[_EDDY_ENERGY_VALUE])),
                     _SLAB_BALANCE_TOLERANCE)
    electric = float(derived[_ELECTRIC_VALUE])
    checks.add('electric_energy_positive', math.isfinite(electric) and electric > 0.0, electric)
    return checks.result()


# ---- magnetic_transient_3d_displacement_slab ----
# The ferrite slab of magnetic_ac_3d_displacement_slab (selftests_ac_fem3d: 2 x 2 x 32 Kuhn cubes of 0.25 mm, degree 1,
# the 4 mm slab between air layers, H_x on z_lo / z_hi; omega eps0 eps_r / sigma ~ 1.1, gamma ~ (246 + 642j) 1/m) in
# H_x = H0 sin(omega t) ramped over the first period, BDF2. The slab's free modes (eps s^2 + sigma s + k = 0, k >= k_min
# = (pi / d)^2 / mu: 4 eps k_min ~ 870 > sigma^2 = 100) all ring down as exp(-sigma t / (2 eps)) (5.6e6 1/s: x 0.06 per
# period), so the last of 5 periods carries ~2e-4 of the start-up. BDF2 at 100 steps per period shifts s by ~(omega
# dt)^2 / 3 = 1.3e-3 (the eps s^2 term twice that): ~3e-3 of |B| at the centre (|tanh(gamma d / 2)| |gamma d / 2|
# ~ 2.5). The AC run on the same mesh takes out the spatial (and gauge) error of the amplitude; the phase is checked
# against the 1D phasor mu H0 / cosh(gamma d / 2) (sine convention) at the degree-1 accuracy of the AC case.
_SLAB_3D_STEPS_PER_PERIOD, _SLAB_3D_PERIODS = 100, 5
_SLAB_3D_TOLERANCE = 1e-2           # order-1 amplitude of the centre B_x against the AC |B| on the same mesh
_SLAB_3D_PHASE_TOLERANCE = 2.0      # deg, against the 1D phasor (degree 1 on 0.25 mm cubes: |gamma| h ~ 0.17)
_SLAB_3D_BALANCE_TOLERANCE = 1e-8   # |energy_balance_error| / input_energy: a linear direct solve per step
_HARMONICS_3D = 'harmonics'         # = the feature name of selftests_transient3d_fields._harmonic_feature
_INPUT_3D_VALUE = 'W_in'


def _slab_3d_runs():
    """'transient': magnetic_fields_transient_3d with displacement_current on the magnetic_ac_3d_displacement_slab
    layout (the selftests_transient3d slab features and geometry, sine H_x ramped over one period, probe B_x at the slab
    centre and its harmonic analysis, BDF2, degree 1); 'ac': that AC 3D run (probe |B| at the centre)."""
    frequency = ac_3d._DIELECTRIC_FREQUENCY
    period = 1.0 / frequency
    features = transient_3d._slab_features('sine', frequency, 'B_x')
    features[2].params['ramp_time'] = period
    features.append(_harmonic_feature('B_x', 2))
    transient = transient_3d._spec(
        '3D transient eddy and displacement currents: ferrite slab in a ramped sine field', transient_3d._SLAB_SIZE,
        features, transient_3d._SLAB_CELL,
        [MaterialSpec('ferrite', properties={'sigma_dc': ac_3d._DIELECTRIC_SIGMA, 'eps_dc': ac_3d._DIELECTRIC_EPS,
                                             'mu_dc': ac_3d._DIELECTRIC_MU}, selection=['slab'])],
        transient_3d._slab_geometry(),
        {'time_step': period / _SLAB_3D_STEPS_PER_PERIOD, 'time_scheme': 'bdf2', 'discretization': 'linear',
         'displacement_current': True},
        _SLAB_3D_PERIODS * period,
        derived_values=[transient_3d._scalar_value(_INPUT_3D_VALUE, 'input_energy'),
                        transient_3d._scalar_value(_BALANCE_VALUE, 'energy_balance_error'),
                        transient_3d._scalar_value(_ELECTRIC_VALUE, 'electric_energy')])
    return {'transient': transient, 'ac': ac_3d._dielectric_slab_spec()['linear']}


def _slab_3d_phase() -> float:
    """Phase [deg] (sine convention) of B_x at the slab centre: arg(mu H0 / cosh(gamma d / 2)) of the 1D phasor."""
    *_, gamma = ac_3d._dielectric_slab_expected()
    half = 0.5 * (ac_3d._SLAB_RANGE[1] - ac_3d._SLAB_RANGE[0])
    return math.degrees(cmath.phase(1.0 / cmath.cosh(gamma * half)))


def _check_slab_3d(results_by_name):
    """Order-1 amplitude of the transient centre B_x (harmonic analysis of the last period) against the AC 3D |B| on the
    same mesh, its phase against the 1D phasor, the energy balance with electric_energy as a term, electric_energy >
    0."""
    transient = results_by_name['transient']
    table = transient.result(_PHYSICS, _HARMONICS_3D)
    amplitude = float(table['series']['centre_B_amplitude'][1])
    phase = float(table['series']['centre_B_phase'][1])
    expected_phase = _slab_3d_phase()
    _, _, closed_amplitude, _ = ac_3d._dielectric_slab_expected()
    checks = SubChecks()
    checks.add_relative('amplitude_vs_ac', amplitude, last_value(results_by_name['ac'], _PHYSICS, 'centre_B'),
                        _SLAB_3D_TOLERANCE, closed_form=closed_amplitude)
    checks.add_error('phase_deg', _phase_error(phase, expected_phase), _SLAB_3D_PHASE_TOLERANCE, measured=phase,
                     expected=expected_phase)
    derived = transient.summary()['derived']
    supplied = float(derived[_INPUT_3D_VALUE])
    checks.add_error('energy_balance', abs(float(derived[_BALANCE_VALUE])) / abs(supplied),
                     _SLAB_3D_BALANCE_TOLERANCE, input_energy=supplied)
    electric = float(derived[_ELECTRIC_VALUE])
    checks.add('electric_energy_positive', math.isfinite(electric) and electric > 0.0, electric)
    return checks.result(period=table['period'], t_end=table['t_end'])


TRANSIENT_DISPLACEMENT_CASES = (
    SelfTestCase(
        name='magnetic_transient_displacement_weights',
        label='Magnetic fields transient: displacement-current rate state over variable steps',
        description=('CPU check of the time-domain displacement helpers shared by magnetic_fields_transient and '
                     'magnetic_fields_transient_3d (no model run): A(t) = a + b t + c t^2 (3 components) over the '
                     f'uneven steps {_WEIGHT_TIMES} s, backward Euler then variable BDF2 (core.time_stepping), the '
                     'rate R = dA/dt pushed in lockstep with A: R exact from step 2, d2A/dt2 = 2 c exact from step 4, '
                     'the backward-Euler step the second difference (A_n+1 - A_n - dt R_n) / dt^2, the step-load '
                     'identity M d2A/dt2 = (c0 / dt)^2 M A_n+1 - load and the electric energy R . M R / 2, relative '
                     f'{_WEIGHT_TOLERANCE:g}; a BDF2 step without R_n-1 raises. error = number of failed sub-checks, '
                     'tolerance 0.'),
        specs=lambda: {}, check=_check_weights, max_wall_time=30.0),
    SelfTestCase(
        name='magnetic_transient_displacement_slab',
        label='Magnetic fields transient: displacement current in a lossy-dielectric slab (sine steady state)',
        description=(f'magnetic_fields_transient with displacement_current on uniform {_SLAB_ELEMENT * 1e6:g} um '
                     f'triangles of a {_SLAB_WINDOW[0] * 1e3:g} x {_SLAB_WINDOW[1] * 1e3:g} mm window (symmetry y '
                     f'faces: 1D in x) filled with the ferrite of magnet_ac_fem_displacement_slab (sigma_dc '
                     f'{_FERRITE_SIGMA:g} S/m, eps_dc {_FERRITE_EPS:g}, mu_dc {_FERRITE_MU:g}), external_field B_y = '
                     f'{_SLAB_FIELD:g} sin(2 pi {_DIELECTRIC_FREQUENCY:g} t) T holding A = -B_y x on the x faces, BDF2 '
                     f'with {_SLAB_STEPS_PER_PERIOD} steps per period for {_SLAB_PERIODS:g} periods (the free modes '
                     'decay as exp(-sigma t / 2 eps): x 0.24 per period). The fundamental of the A_z probe series at '
                     f'x = {", ".join(f"{x * 1e3:g}" for x in _SLAB_PROBES.values())} mm (harmonic_analysis, last '
                     'closed window) against the phasor -B0 L sinh(gamma x) / sinh(gamma L), gamma^2 = j omega mu '
                     f'(sigma + j omega eps0 eps_r), relative {_SLAB_TOLERANCE:g} of the complex amplitude (BDF2 and '
                     f'P1 dispersion ~3e-3); energy_balance_error below {_SLAB_BALANCE_TOLERANCE:g} of eddy_energy '
                     'with electric_energy a term (the held potential\'s reaction includes M_eps d2A/dt2); '
                     'electric_energy > 0. error = the number of failed sub-checks, tolerance 0.'),
        specs=lambda: {'slab': _slab_spec()}, check=_check_slab),
)

TRANSIENT_DISPLACEMENT_3D_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_displacement_slab',
        label='Magnetic fields transient 3D: displacement current in a lossy-dielectric slab against AC 3D',
        description=('magnetic_fields_transient_3d with displacement_current, degree 1, on the mesh and layout of '
                     'magnetic_ac_3d_displacement_slab (2 x 2 x 32 Kuhn cubes of '
                     f'{transient_3d._SLAB_CELL * 1e3:g} mm, a 4 mm ferrite slab with sigma_dc '
                     f'{ac_3d._DIELECTRIC_SIGMA:g} S/m, eps_dc {ac_3d._DIELECTRIC_EPS:g}, mu_dc '
                     f'{ac_3d._DIELECTRIC_MU:g} between air layers, PMC x faces, insulation y faces), H_x = '
                     f'{transient_3d._SLAB_FIELD:g} sin(2 pi {ac_3d._DIELECTRIC_FREQUENCY:g} t) A/m on z_lo / z_hi '
                     f'ramped over the first period, BDF2 with {_SLAB_3D_STEPS_PER_PERIOD} steps per period for '
                     f'{_SLAB_3D_PERIODS} periods (the free modes ring down as exp(-sigma t / 2 eps): x 0.06 per '
                     'period). The order-1 amplitude of the centre B_x (harmonic_analysis, last period) against the '
                     'AC 3D |B| there on the same mesh, relative '
                     f'{_SLAB_3D_TOLERANCE:g} (BDF2 ~3e-3), its phase against arg(mu H0 / cosh(gamma d / 2)) of the '
                     f'1D phasor within {_SLAB_3D_PHASE_TOLERANCE:g} deg; |energy_balance_error| / input_energy '
                     f'{_SLAB_3D_BALANCE_TOLERANCE:g} with electric_energy a term; electric_energy > 0. error = the '
                     'number of failed sub-checks, tolerance 0.'),
        specs=_slab_3d_runs, check=_check_slab_3d),
)
