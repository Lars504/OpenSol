"""Analytic self-tests of fluid_flow_3d's transient k-epsilon (URANS: decay of homogeneous isotropic turbulence vs the
closed form of the k-epsilon equations); registered with SELFTEST_CASES_3D."""
import numpy as np

from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec, StudySpec
from .selftests3d import DENSITY, VISCOSITY, box_model, volume

RUN = 'run'
_C_MU = 0.09                       # = rans3d.C_MU
_C_EPS2 = 1.92                     # = rans3d.C_EPS2
_DECAY_EXPONENT = 1.0 / (_C_EPS2 - 1.0)
_HIT_CELL = 1e-3                   # m
_HIT_BOX = (4 * _HIT_CELL,) * 3    # fully periodic: homogeneous
_HIT_TAU = 1.0
_HIT_DT = (_HIT_TAU - 0.5) * _HIT_CELL ** 2 * DENSITY / (3.0 * VISCOSITY)   # s, dt_lbm
_HIT_T0_STEPS = 2000.0             # decay time scale t0 = n k0 / eps0 in lattice steps
_HIT_NU_T = 0.05                   # starting lattice eddy viscosity (2 ke sub-steps per lattice step)
_HIT_STEPS = 4000                  # T = 2 t0: k falls to ~30 %
_HIT_TOLERANCE = 1e-2              # point-implicit sinks at sub-step 1/2: ~1e-3 expected
_HIT_REST = 1e-9                   # m/s: the mean flow stays at rest (no force, uniform nu_t)


def _hit_start():
    """(k0 [m^2/s^2], eps0 [m^2/s^3], t0 [s]) of the lattice choices: nu_t = C_mu k0^2 / eps0, eps0 = n k0 / t0."""
    k_lattice = _HIT_NU_T * _DECAY_EXPONENT / (_C_MU * _HIT_T0_STEPS)
    eps_lattice = _DECAY_EXPONENT * k_lattice / _HIT_T0_STEPS
    return (k_lattice * (_HIT_CELL / _HIT_DT) ** 2, eps_lattice * _HIT_CELL ** 2 / _HIT_DT ** 3,
            _HIT_T0_STEPS * _HIT_DT)


def decaying_turbulence(t, k0, eps0):
    """(k, eps) of homogeneous isotropic k-epsilon at time t: k = k0 (1 + t / t0)^-n, eps = eps0 (1 + t / t0)^(-n-1),
    n = 1 / (C_eps2 - 1), t0 = n k0 / eps0 (dk/dt = -eps, deps/dt = -C_eps2 eps^2 / k)."""
    t0 = _DECAY_EXPONENT * k0 / eps0
    factor = 1.0 + t / t0
    return k0 * factor ** -_DECAY_EXPONENT, eps0 * factor ** (-_DECAY_EXPONENT - 1.0)


def _hit_specs():
    k0, eps0, _ = _hit_start()
    features = [*(FeatureSpec(f'periodic_{axis}', 'periodic', [f'{axis}_lo', f'{axis}_hi']) for axis in 'xyz'),
                FeatureSpec('turbulence', 'initial_turbulence', ['all'], {'k': k0, 'epsilon': eps0})]
    return {RUN: box_model('Self-test: decay of homogeneous turbulence (3D flow, URANS k-epsilon)', _HIT_BOX, features,
                           settings={'time_mode': 'transient', 'turbulence_model': 'k_epsilon',
                                     'relaxation_time': _HIT_TAU},
                           study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _HIT_STEPS * _HIT_DT}),
                           cell=_HIT_CELL)}


def _check_hit(results_by_name):
    results = results_by_name[RUN]
    k0, eps0, _ = _hit_start()
    expected_k, expected_eps = decaying_turbulence(_HIT_STEPS * _HIT_DT, k0, eps0)
    k_values, _ = volume(results, 'turbulent_kinetic_energy')
    eps_values, _ = volume(results, 'turbulent_dissipation')
    speed, _ = volume(results, 'u_abs')
    checks = SubChecks()
    checks.add_relative('k', float(np.mean(k_values)), expected_k, _HIT_TOLERANCE)
    checks.add_relative('epsilon', float(np.mean(eps_values)), expected_eps, _HIT_TOLERANCE)
    checks.add_error('k_uniform', float(np.ptp(k_values)) / expected_k, _HIT_TOLERANCE)
    checks.add_bound('at_rest', float(np.max(speed)), _HIT_REST)
    return checks.result(k0=k0, eps0=eps0, decay_ratio=expected_k / k0)


TURBULENCE_3D_CASES = (
    SelfTestCase(
        name='fluid3d_urans_decay', label='3D flow: decay of homogeneous turbulence (URANS k-epsilon)',
        description=(f'fluid_flow_3d with turbulence_model k_epsilon, time_mode transient (URANS), in a fully periodic '
                     f'box of {round(_HIT_BOX[0] / _HIT_CELL)}^3 cells of {_HIT_CELL * 1e3:g} mm at rest, '
                     f'relaxation_time {_HIT_TAU:g}, an initial_turbulence feature with uniform k0 and eps0 (lattice '
                     f'nu_t = {_HIT_NU_T:g}, t0 = {_HIT_T0_STEPS:g} lattice steps), run {_HIT_STEPS} lattice steps. '
                     'Exact (no production, no gradients): dk/dt = -eps, deps/dt = -C_eps2 eps^2 / k, k = k0 (1 + t / '
                     't0)^-n, eps = eps0 (1 + t / t0)^(-n-1), n = 1 / (C_eps2 - 1), t0 = n k0 / eps0: tests that the '
                     'transport advances in physical time with the lattice steps (sub-steps, lattice-unit scaling). '
                     f'Sub-checks: mean k and eps (render outputs turbulent_kinetic_energy / turbulent_dissipation) '
                     f'within {_HIT_TOLERANCE:g} relative, k uniform, the flow at rest (|u| <= {_HIT_REST:g} m/s).'),
        specs=_hit_specs, check=_check_hit),
)
