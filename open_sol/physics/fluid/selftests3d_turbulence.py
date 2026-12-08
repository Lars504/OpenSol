"""Analytic self-tests of fluid_flow_3d's transient k-epsilon (URANS: decay of homogeneous isotropic turbulence vs the
closed form of the k-epsilon equations) and of porous media with a turbulence closure or a viscosity model (Brinkman
channels vs a fine 1D finite-volume solution of the Brinkman-Darcy equation); registered with SELFTEST_CASES_3D."""
import numpy as np

from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec, StudySpec
from .selftests3d import (_GNF_MAX_STEPS, _POWER_INDEX, _POWER_K, _TURBULENT_BOX, _TURBULENT_CELL,
                          _TURBULENT_HEIGHT, DENSITY, VISCOSITY, box_model, channel_errors, periodic_channel_features,
                          power_law_viscosity, volume)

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


# ---- porous media with a closure / viscosity model: Brinkman channels ----
_POROUS_TAU = 1.0
_POROUS_DT = (_POROUS_TAU - 0.5) * _TURBULENT_CELL ** 2 * DENSITY / (3.0 * VISCOSITY)   # s, dt_lbm
_POROUS_K = 8.0 * _TURBULENT_CELL ** 2          # m^2 (8 lattice): Brinkman layers sqrt(K / eps) = 4 cells
_POROUS_EPS = 0.5
_POROUS_G = 5e-4 * DENSITY * _TURBULENT_CELL / _POROUS_DT ** 2   # N/m^3 (5e-4 lattice: Darcy speed 0.024 lattice)
_POROUS_SMAGORINSKY = 3.0                       # large on purpose: nu_t ~0.3 nu in the Brinkman layers
_POROUS_TOLERANCE = 3e-2                        # second order at 4-cell layers, the closure's |S| from the lattice


def brinkman_bvp(height, body, porosity, permeability, brinkman_viscosity, drag_viscosity, cells=1600, passes=4000):
    """(cell centres y, u) of -d/dy(nu_b(|u'|) u') + eps nu_d(|u'|) u / K = eps g, u = 0 at y = 0 and H (finite
    volumes, Picard passes under-relaxed by 1/2): nu_b / nu_d kinematic viscosities [m^2/s] of the local shear rate in
    the Brinkman (stress) and the Darcy (drag) term; body = g [m/s^2]."""
    from scipy.linalg import solve_banded
    h = height / cells
    y = (np.arange(cells) + 0.5) * h
    u = np.zeros(cells)
    for _ in range(passes):
        padded = np.concatenate(([-u[0]], u, [-u[-1]]))   # wall ghosts: u = 0 on the wall faces
        face_rate = np.abs(np.diff(padded)) / h
        lower = brinkman_viscosity(face_rate[:-1]) / h ** 2
        upper = brinkman_viscosity(face_rate[1:]) / h ** 2
        drag = porosity * drag_viscosity(0.5 * (face_rate[:-1] + face_rate[1:])) / permeability
        diagonal = lower + upper + drag
        diagonal[0] += lower[0]
        diagonal[-1] += upper[-1]
        bands = np.zeros((3, cells))
        bands[0, 1:] = -upper[:-1]
        bands[1] = diagonal
        bands[2, :-1] = -lower[1:]
        solved = solve_banded((1, 1), bands, np.full(cells, porosity * body))
        change = float(np.max(np.abs(solved - u)))
        u = 0.5 * (u + solved)
        if change <= 1e-10 * float(np.max(np.abs(solved))):
            break
    else:
        raise RuntimeError('brinkman_bvp: the Picard passes did not converge')
    return y, u


def _porous_channel_specs(title, settings):
    def specs():
        bed = FeatureSpec('bed', 'porous_medium', ['all'],
                          {'permeability': _POROUS_K, 'porosity': _POROUS_EPS, 'forchheimer': 0.0,
                           'permeability_x': 0.0, 'permeability_y': 0.0, 'permeability_z': 0.0})
        return {RUN: box_model(title, _TURBULENT_BOX, periodic_channel_features((_POROUS_G, 0.0, 0.0)) + [bed],
                               settings={'tolerance': 1e-6, 'relaxation_time': _POROUS_TAU, **settings},
                               cell=_TURBULENT_CELL)}
    return specs


def _molecular(rate):
    return np.full_like(rate, VISCOSITY / DENSITY)


def _smagorinsky_brinkman(rate):
    return VISCOSITY / DENSITY + (_POROUS_SMAGORINSKY * _TURBULENT_CELL) ** 2 * rate


def _power_kinematic(rate):
    return power_law_viscosity(rate, _POWER_K, _POWER_INDEX, VISCOSITY) / DENSITY


def _porous_channel_check(brinkman_viscosity, drag_viscosity):
    def check(results_by_name):
        y_ref, u_ref = brinkman_bvp(_TURBULENT_HEIGHT, _POROUS_G / DENSITY, _POROUS_EPS, _POROUS_K,
                                    brinkman_viscosity, drag_viscosity)
        peak = float(np.max(u_ref))
        errors, velocity_x = channel_errors(results_by_name[RUN], lambda y: np.interp(y, y_ref, u_ref), peak)
        _, u_plain = brinkman_bvp(_TURBULENT_HEIGHT, _POROUS_G / DENSITY, _POROUS_EPS, _POROUS_K, _molecular,
                                  _molecular)
        return {'measured': float(np.max(velocity_x)), 'expected': peak, 'error': max(errors.values()),
                'tolerance': _POROUS_TOLERANCE,
                'details': {'errors': errors, 'newtonian_brinkman_peak': float(np.max(u_plain)),
                            'largest_model_change': float(np.max(np.abs(u_ref - u_plain))) / peak}}
    return check


_POROUS_TEXT = (f'{_TURBULENT_BOX[0] * 1e3:g} x {_TURBULENT_BOX[1] * 1e3:g} x {_TURBULENT_BOX[2] * 1e3:g} mm channel '
                f'of {_TURBULENT_CELL * 1e3:g} mm cells (periodic x, z; walls on y) filled with a porous_medium (K = '
                f'{_POROUS_K:.4g} m^2 = 8 dx^2, porosity {_POROUS_EPS:g}, no Forchheimer term), body force G = '
                f'{_POROUS_G:.4g} N/m^3 along x (5e-4 lattice), relaxation_time {_POROUS_TAU:g}, stationary march')
_POROUS_REFERENCE = ("Reference: the 1D Brinkman-Darcy equation d/dy(nu_b u') - eps nu_d u / K + eps G / rho = 0, u = 0 "
                     'on the walls, solved by finite volumes (1600 cells, Picard passes); error = max(|u - u_ref| / '
                     f'u_ref,max, |u_y|, |u_z| / u_ref,max) at the cell centres; tolerance {_POROUS_TOLERANCE:g}. The '
                     'Newtonian Brinkman peak and the largest change the model makes to the profile are in the '
                     'details.')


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
    SelfTestCase(
        name='fluid3d_porous_smagorinsky_channel', label='3D flow: Brinkman channel with an eddy viscosity (porous)',
        description=(f'fluid_flow_3d: {_POROUS_TEXT}, turbulence_model les_smagorinsky with C_s = '
                     f'{_POROUS_SMAGORINSKY:g} (large on purpose). Model: the eddy viscosity (C_s dx)^2 |S| adds to the '
                     "Brinkman viscosity, the Darcy drag keeps the molecular viscosity: nu_b = nu + (C_s dx)^2 |u'|, "
                     f'nu_d = nu. {_POROUS_REFERENCE}'),
        specs=_porous_channel_specs('Self-test: Brinkman channel with Smagorinsky (3D flow, porous medium)',
                                    {'turbulence_model': 'les_smagorinsky',
                                     'smagorinsky_constant': _POROUS_SMAGORINSKY}),
        check=_porous_channel_check(_smagorinsky_brinkman, _molecular)),
    SelfTestCase(
        name='fluid3d_porous_power_law_channel', label='3D flow: Brinkman channel of a power-law fluid (porous)',
        description=(f'fluid_flow_3d: {_POROUS_TEXT} (max_steps {_GNF_MAX_STEPS}), viscosity_model power_law (K = '
                     f'{_POWER_K:.4g} Pa s^n, n = {_POWER_INDEX:g}, capped at the material viscosity {VISCOSITY:g} Pa '
                     's). Model: the effective viscosity of the local shear rate in both the Brinkman term and the '
                     "Darcy drag: nu_b = nu_d = mu(|u'|) / rho (a Brinkman-scale apparent viscosity: no pore-scale "
                     f'shear-rate model). {_POROUS_REFERENCE}'),
        specs=_porous_channel_specs('Self-test: Brinkman channel of a power-law fluid (3D flow, porous medium)',
                                    {'viscosity_model': 'power_law', 'consistency_index': _POWER_K,
                                     'flow_index': _POWER_INDEX, 'max_steps': _GNF_MAX_STEPS}),
        check=_porous_channel_check(_power_kinematic, _power_kinematic)),
)
