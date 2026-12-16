"""Analytic self-tests of laminar_flow's models (solver_models.FluidModelPhysics, the fluid_flow_3d models on the D2Q9
lattice): non-Newtonian channels (power law, Carreau, Bingham) and turbulence closures (Smagorinsky, mixing length, the
mixing length between drawn Bouzidi walls) against the stress-balance quadrature, the k-epsilon log law, porous media
(Brinkman channel, uniform Darcy-Forchheimer flow, anisotropic permeability) and their cpu-vs-gpu parity. The lattice
choices and references are fluid_flow_3d's (selftests3d): the flows are planar, so 2D and 3D must agree; registered by
definition.register."""
import dataclasses
import math

import numpy as np

from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import cases_named
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from ..em.selftests_backend import PARITY_TOLERANCE, backend_parity_case
from .selftests import FLUID_TYPE_NAME
from .selftests3d import (_BINGHAM_G, _BINGHAM_M, _BINGHAM_TAU, _BINGHAM_TOLERANCE, _BINGHAM_YIELD,
                          _BRINKMAN_G, _BRINKMAN_K, _BRINKMAN_POROSITY, _BRINKMAN_TOLERANCE, _CARREAU_G,
                          _CARREAU_INDEX, _CARREAU_MU_INF, _CARREAU_TAU, _CARREAU_TIME, _FORCHHEIMER_C,
                          _FORCHHEIMER_G, _FORCHHEIMER_K, _FORCHHEIMER_POROSITY, _FORCHHEIMER_TOLERANCE,
                          _GNF_MAX_STEPS, _GNF_TOLERANCE, _KARMAN, _KINEMATIC, _MODEL_MARCH_STOP, _POROUS_DT,
                          _POWER_INDEX, _POWER_K, _POWER_TAU, _SMAGORINSKY_CONSTANT, _TURBULENT_CELL,
                          _TURBULENT_GRADIENT, _TURBULENT_HEIGHT, _TURBULENT_TAU, _TURBULENT_TOLERANCE,
                          _bingham_viscosity, _carreau_viscosity, _lattice_dt, _mixing_length, _smagorinsky_length,
                          brinkman_profile, darcy_forchheimer_speed, eddy_strain_rate, power_law_viscosity,
                          rate_of_stress, shear_channel_profile)

FLUID = 'fluid'
RUN = 'run'
VISCOSITY = 1e-3               # Pa s (= selftests3d.VISCOSITY)
DENSITY = 1000.0               # kg/m^3
_CHANNEL_CELLS = (4, 16)       # periodic x, walls on y (the 3D channels' x-y section)
# power-law and Smagorinsky channels (marched on both backends): 10 cells across. The march is ~(16 / 10)^2 shorter at
# an error ~(16 / 10)^2 larger: ~1.5e-2 / ~6e-3 of the 3e-2 tolerances; the models still set the peaks (details)
_SHORT_CHANNEL_CELLS = (4, 10)
_SHORT_CHANNEL_HEIGHT = _SHORT_CHANNEL_CELLS[1] * _TURBULENT_CELL
_POWER_G = 9e-5 * DENSITY * _TURBULENT_CELL / _lattice_dt(_POWER_TAU) ** 2   # N/m^3 (9e-5 lattice): wall tau+ ~0.59
# k-epsilon log law
_KE_CELL = 1e-3                # m
_KE_HALF = 32                  # half-height h [cells]: walls on y at 0 and 2 h
_KE_RE_TAU = 2000.0
_KE_UTAU_LATTICE = 0.003       # centreline ~0.07 lattice (Mach ~0.12)
_KE_NU_LATTICE = _KE_UTAU_LATTICE * _KE_HALF / _KE_RE_TAU            # 4.8e-5: molecular tau+ = 0.5 + 1.4e-4
_KE_DT = _KE_NU_LATTICE * _KE_CELL ** 2 * DENSITY / VISCOSITY        # s
_KE_UTAU = _KE_UTAU_LATTICE * _KE_CELL / _KE_DT                      # m/s
_KE_GRADIENT = DENSITY * _KE_UTAU ** 2 / (_KE_HALF * _KE_CELL)       # N/m^3: tau_w = G h
_KE_KAPPA = 0.41               # = solver3d.KARMAN_CONSTANT
_KE_B = 5.2                    # = rans3d.LOG_LAW_B
_KE_LOG_CELLS = 7              # y+ 31 .. 406 (y / h <= 0.2): the log layer
_KE_MAX_STEPS = 150000         # per march stage (mixing-length start, then k-epsilon): the marches stop here. The mean
                               # flow relaxes over h U / (2 u_tau^2) ~1.2e5 steps: the rest is <~1 % of u+ at the end
_KE_TOLERANCE = 4e-2           # standard k-epsilon's implied kappa = sqrt(sigma_eps sqrt(C_mu) (C2 - C1)) = 0.433, not
                               # 0.41 (~2 % in u+ across the layer), plus the cell-centred wall treatment
# mixing length between drawn walls (conformal_boundaries: Bouzidi links): the 16-cell channel of the other cases
# drawn 0.3 cells off the cell faces of an 18-cell window, so the wall distance of the first cells is 0.2 / 0.8 cells
_DRAWN_WINDOW = 18 * _TURBULENT_CELL
_DRAWN_LO = 1.3 * _TURBULENT_CELL
_DRAWN_HI = _DRAWN_LO + _TURBULENT_HEIGHT
_DRAWN_TOLERANCE = 5e-2        # linear Bouzidi + TRT at tau 0.55 (O(dx^2) wall slip) beside the closure's own 3e-2
_ANISOTROPIC_K = tuple(value * _TURBULENT_CELL ** 2 for value in (4.0, 0.5))      # m^2 (4, 0.5 lattice)
_ANISOTROPIC_C = 3.0
_ANISOTROPIC_G = tuple(value * DENSITY * _TURBULENT_CELL / _POROUS_DT ** 2 for value in (6e-4, -3e-4))
_ANISOTROPIC_TOLERANCE = 2e-4  # uniform flow: the Newton passes on |u| converge to float32 rounding


def liquid(selection=('all',)):
    return MaterialSpec('liquid', properties={'viscosity': VISCOSITY, 'rho': DENSITY}, selection=list(selection))


def plane_model(title, cells, features, settings, cell=_TURBULENT_CELL, geometry=(), materials=None,
                conformal=False):
    """Stationary laminar_flow model on a window of cells (nx, ny) of uniform square cells (no PML)."""
    return ModelSpec(
        title=title,
        domain=DomainSpec(size_x=cells[0] * cell, size_y=cells[1] * cell),
        geometry=list(geometry),
        materials=list(materials or [liquid()]),
        physics=[PhysicsSpec(FLUID, FLUID_TYPE_NAME, settings=dict(settings), features=list(features))],
        mesh=MeshSpec(mode='uniform', dx=cell),
        solver_defaults=SolverDefaultsSpec(conformal_boundaries=conformal),
        study=StudySpec(type=STATIONARY_STUDY))


def window(results, component):
    """(float64 values (nx, ny), x centres, y centres) of a fluid field."""
    data = results.field(f'{FLUID}.{component}')
    return (np.asarray(data.values, dtype=np.float64), np.asarray(data.x_centers, dtype=np.float64),
            np.asarray(data.y_centers, dtype=np.float64))


def channel_features(force_x, walls=True):
    features = [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
                FeatureSpec('drive', 'body_force', ['all'], {'f_x': force_x, 'f_y': 0.0})]
    if walls:
        features.append(FeatureSpec('walls', 'wall', ['y_lo', 'y_hi']))
    return features


def channel_errors(results, expected_x, scale, rows=None):
    """({u_x, u_y: max deviation / scale}, u_x) of a flow along x with u_x = expected_x(y) on the rows (all: None)."""
    velocity_x, _, y = window(results, 'u_x')
    velocity_y, _, _ = window(results, 'u_y')
    rows = np.ones(y.size, dtype=bool) if rows is None else rows
    errors = {'u_x': float(np.max(np.abs(velocity_x[:, rows] - expected_x(y[rows])[None, :]))) / scale,
              'u_y': float(np.max(np.abs(velocity_y))) / scale}
    return errors, velocity_x


# ---- turbulence closures and generalized Newtonian channels (the stress balance by quadrature) ----
def _closure_check(gradient, strain_rate, viscosity_of, tolerance, wall_lo=0.0, height=_TURBULENT_HEIGHT,
                   *, comparison):
    """Velocity profile (u_y = 0) and effective viscosity of a channel between walls at wall_lo and wall_lo + height
    against the quadrature of the shear rate strain_rate(stress, wall distance); viscosity_of(stress, distance) = the
    reference effective viscosity; comparison = the details key of the peak at the material viscosity."""
    def expected_profile(y):
        return shear_channel_profile(y - wall_lo, gradient, height, strain_rate, points=4001)

    def check(results_by_name):
        results = results_by_name[RUN]
        _, _, y = window(results, 'u_x')
        rows = (y > wall_lo) & (y < wall_lo + height)
        peak = float(expected_profile(np.array([wall_lo + 0.5 * height]))[0])
        errors, velocity_x = channel_errors(results, expected_profile, peak, rows)
        if wall_lo > 0.0:
            errors['solid_u_x'] = float(np.max(np.abs(velocity_x[:, ~rows]))) / peak
        effective, _, _ = window(results, 'effective_viscosity')
        distance = np.minimum(y[rows] - wall_lo, wall_lo + height - y[rows])
        stress = gradient * (0.5 * height - distance)
        expected_viscosity = viscosity_of(stress, distance)
        errors['effective_viscosity'] = float(np.max(np.abs(effective[:, rows] - expected_viscosity[None, :]))
                                              / np.max(expected_viscosity))
        return {'measured': float(np.max(velocity_x)), 'expected': peak, 'error': max(errors.values()),
                'tolerance': tolerance,
                'details': {'errors': errors, comparison: gradient * height ** 2 / (8.0 * VISCOSITY)}}
    return check


def _eddy_check(length_of_distance, wall_lo=0.0, tolerance=_TURBULENT_TOLERANCE, height=_TURBULENT_HEIGHT):
    def strain_rate(stress, distance):
        return eddy_strain_rate(stress, length_of_distance(distance))

    def viscosity_of(stress, distance):
        return VISCOSITY + DENSITY * length_of_distance(distance) ** 2 * strain_rate(stress, distance)
    return _closure_check(_TURBULENT_GRADIENT, strain_rate, viscosity_of, tolerance, wall_lo, height,
                          comparison='laminar_peak')


def _gnf_check(gradient, viscosity_of_rate, tolerance, height=_TURBULENT_HEIGHT):
    def strain_rate(stress, distance):
        return rate_of_stress(stress, viscosity_of_rate)

    def viscosity_of(stress, distance):
        return viscosity_of_rate(rate_of_stress(stress, viscosity_of_rate))
    return _closure_check(gradient, strain_rate, viscosity_of, tolerance, height=height, comparison='newtonian_peak')


def _power_viscosity(rate):
    return power_law_viscosity(rate, _POWER_K, _POWER_INDEX, VISCOSITY)


def _channel_specs(title, gradient, settings, cells=_CHANNEL_CELLS):
    def specs():
        return {RUN: plane_model(title, cells, channel_features(gradient),
                                 {'tolerance': _MODEL_MARCH_STOP, **settings})}
    return specs


def _drawn_specs():
    """The mixing-length channel between solid rectangles drawn off the cell faces, conformal_boundaries on."""
    length = _CHANNEL_CELLS[0] * _TURBULENT_CELL
    walls = [GeometrySpec('wall_lo', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': length, 'y1': _DRAWN_LO}),
             GeometrySpec('wall_hi', 'rectangle', {'x0': 0.0, 'y0': _DRAWN_HI, 'x1': length, 'y1': _DRAWN_WINDOW})]
    materials = [liquid(), MaterialSpec('solid', properties={'viscosity': 0.0, 'rho': DENSITY},
                                        selection=['wall_lo', 'wall_hi'])]
    return {RUN: plane_model('Self-test: mixing-length channel between drawn walls (laminar flow, Bouzidi)',
                             (_CHANNEL_CELLS[0], round(_DRAWN_WINDOW / _TURBULENT_CELL)),
                             channel_features(_TURBULENT_GRADIENT),
                             {'tolerance': _MODEL_MARCH_STOP, 'relaxation_time': _TURBULENT_TAU,
                              'turbulence_model': 'mixing_length'},
                             geometry=walls, materials=materials, conformal=True)}


# ---- k-epsilon: the log law in a channel ----
def log_law_velocity(distance, friction_velocity, kinematic, kappa=_KE_KAPPA, b_constant=_KE_B):
    """u = u_tau (ln(y u_tau / nu) / kappa + B)."""
    return friction_velocity * (np.log(distance * friction_velocity / kinematic) / kappa + b_constant)


def _ke_specs():
    height = 2 * _KE_HALF * _KE_CELL
    distance = f'min(y, {height!r} - y)'
    start = f'{_KE_UTAU!r} * (log({distance} * {_KE_UTAU / _KINEMATIC!r}) / {_KE_KAPPA!r} + {_KE_B!r})'
    return {RUN: plane_model('Self-test: k-epsilon log law in a channel (laminar flow, RANS)', (2, 2 * _KE_HALF), [
        *channel_features(_KE_GRADIENT),
        FeatureSpec('log_start', 'initial_velocity', ['all'], {'u_x': start, 'u_y': 0.0, 'pressure': 0.0})],
        {'tolerance': 1e-5, 'relaxation_time': 0.5 + 3.0 * _KE_NU_LATTICE, 'max_steps': _KE_MAX_STEPS,
         'turbulence_model': 'k_epsilon'}, cell=_KE_CELL)}


def _check_ke(results_by_name):
    """u+ of the first _KE_LOG_CELLS cells from each wall (both halves averaged) against the log law, u_tau = sqrt(G h
    / rho) exact from the force balance."""
    results = results_by_name[RUN]
    velocity_x, _, y = window(results, 'u_x')
    profile = np.mean(velocity_x, axis=0)
    halves = 0.5 * (profile[:_KE_LOG_CELLS] + profile[::-1][:_KE_LOG_CELLS])
    distance = y[:_KE_LOG_CELLS]
    measured = halves / _KE_UTAU
    expected = log_law_velocity(distance, _KE_UTAU, _KINEMATIC) / _KE_UTAU
    errors = np.abs(measured - expected) / expected
    cross = float(np.max(np.abs(window(results, 'u_y')[0]))) / _KE_UTAU
    error = max(float(np.max(errors)), cross * _KE_TOLERANCE / 1e-2)
    return {'measured': float(measured[-1]), 'expected': float(expected[-1]), 'error': error,
            'tolerance': _KE_TOLERANCE,
            'details': {'u_plus': measured.tolist(), 'log_law_u_plus': expected.tolist(),
                        'y_plus': (distance * _KE_UTAU / _KINEMATIC).tolist(),
                        'centre_u_plus': float(profile[_KE_HALF] / _KE_UTAU),
                        'cross_flow_over_u_tau (scaled so that 1e-2 meets the tolerance)': cross}}


# ---- porous media (Guo-Zhao) ----
def anisotropic_darcy_forchheimer_velocity_2d(acceleration, permeabilities, forchheimer, kinematic=_KINEMATIC):
    """Uniform velocity of (nu / K_a + c_F / sqrt(K) |u|) u_a = g_a (diagonal K, K = sqrt(K_x K_y) in the Forchheimer
    term; the porosity cancels): |u| by bisection of |u(s)| = s (float64)."""
    inertial = forchheimer / math.sqrt(math.sqrt(permeabilities[0] * permeabilities[1]))

    def velocity(speed):
        return [g / (kinematic / k + inertial * speed) for g, k in zip(acceleration, permeabilities)]

    low, high = 0.0, math.sqrt(sum((g * k / kinematic) ** 2 for g, k in zip(acceleration, permeabilities)))
    for _ in range(200):
        middle = 0.5 * (low + high)
        if math.sqrt(sum(value * value for value in velocity(middle))) > middle:
            low = middle
        else:
            high = middle
    return velocity(0.5 * (low + high))


def _porous_feature(permeability, porosity, forchheimer=0.0, axes=(0.0, 0.0)):
    return FeatureSpec('bed', 'porous_medium', ['all'],
                       {'permeability': permeability, 'porosity': porosity, 'forchheimer': forchheimer,
                        'permeability_x': axes[0], 'permeability_y': axes[1]})


def _brinkman_specs():
    return {RUN: plane_model('Self-test: Brinkman channel (laminar flow, porous medium)', _CHANNEL_CELLS,
                             channel_features(_BRINKMAN_G) + [_porous_feature(_BRINKMAN_K, _BRINKMAN_POROSITY)],
                             {'tolerance': 1e-6, 'relaxation_time': 1.0})}


def _check_brinkman(results_by_name):
    def expected(y):
        return brinkman_profile(y, _TURBULENT_HEIGHT, _BRINKMAN_G / DENSITY, _BRINKMAN_K, _BRINKMAN_POROSITY)
    peak = float(expected(np.array([0.5 * _TURBULENT_HEIGHT]))[0])
    errors, velocity_x = channel_errors(results_by_name[RUN], expected, peak)
    return {'measured': float(np.max(velocity_x)), 'expected': peak, 'error': max(errors.values()),
            'tolerance': _BRINKMAN_TOLERANCE,
            'details': {'errors': errors, 'darcy_speed_m_per_s': _BRINKMAN_G / DENSITY * _BRINKMAN_K / _KINEMATIC,
                        'open_channel_peak_m_per_s': _BRINKMAN_G * _TURBULENT_HEIGHT ** 2 / (8.0 * VISCOSITY)}}


def _uniform_porous_features(force, porous):
    return [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
            FeatureSpec('periodic_y', 'periodic', ['y_lo', 'y_hi']),
            FeatureSpec('drive', 'body_force', ['all'], {'f_x': force[0], 'f_y': force[1]}), porous]


def _forchheimer_specs():
    return {RUN: plane_model('Self-test: uniform Darcy-Forchheimer flow (laminar flow, porous medium)', (4, 4),
                             _uniform_porous_features((_FORCHHEIMER_G, 0.0), _porous_feature(
                                 _FORCHHEIMER_K, _FORCHHEIMER_POROSITY, _FORCHHEIMER_C)),
                             {'tolerance': 1e-6, 'relaxation_time': 1.0})}


def _check_forchheimer(results_by_name):
    results = results_by_name[RUN]
    expected = darcy_forchheimer_speed(_FORCHHEIMER_G / DENSITY, _FORCHHEIMER_K, _FORCHHEIMER_C)
    velocity_x, _, _ = window(results, 'u_x')
    velocity_y, _, _ = window(results, 'u_y')
    errors = {'u_x': float(np.max(np.abs(velocity_x - expected))) / expected,
              'u_y': float(np.max(np.abs(velocity_y))) / expected}
    return {'measured': float(np.mean(velocity_x)), 'expected': expected, 'error': max(errors.values()),
            'tolerance': _FORCHHEIMER_TOLERANCE,
            'details': {'errors': errors,
                        'darcy_speed_m_per_s': _FORCHHEIMER_G / DENSITY * _FORCHHEIMER_K / _KINEMATIC}}


def _anisotropic_specs():
    return {RUN: plane_model('Self-test: anisotropic Darcy-Forchheimer flow (laminar flow, porous medium)', (4, 4),
                             _uniform_porous_features(_ANISOTROPIC_G, _porous_feature(
                                 1.0, _FORCHHEIMER_POROSITY, _ANISOTROPIC_C, _ANISOTROPIC_K)),
                             {'tolerance': 1e-6, 'relaxation_time': 1.0})}


def _check_anisotropic(results_by_name):
    """Both velocity components against the anisotropic Darcy-Forchheimer balance (relative to the speed)."""
    results = results_by_name[RUN]
    acceleration = [g / DENSITY for g in _ANISOTROPIC_G]
    expected = anisotropic_darcy_forchheimer_velocity_2d(acceleration, _ANISOTROPIC_K, _ANISOTROPIC_C)
    speed = math.sqrt(sum(value * value for value in expected))
    errors, means = {}, {}
    for component, reference in zip(('u_x', 'u_y'), expected):
        values, _, _ = window(results, component)
        errors[component] = float(np.max(np.abs(values - reference))) / speed
        means[component] = float(np.mean(values))
    isotropic = anisotropic_darcy_forchheimer_velocity_2d(acceleration, (_ANISOTROPIC_K[0],) * 2, _ANISOTROPIC_C)
    return {'measured': means['u_y'], 'expected': expected[1], 'error': max(errors.values()),
            'tolerance': _ANISOTROPIC_TOLERANCE,
            'details': {'errors': errors, 'means_m_per_s': means, 'expected_m_per_s': expected,
                        'isotropic_K_x_velocity_m_per_s': isotropic}}


def _channel_text(cells=_CHANNEL_CELLS):
    return (f'{cells[0]} x {cells[1]} channel of {_TURBULENT_CELL * 1e3:g} mm cells (material viscosity {VISCOSITY:g} '
            f'Pa s, density {DENSITY:g} kg/m^3), periodic x, walls on y, body force along x, stationary march')


_CHANNEL_TEXT = _channel_text()
_QUADRATURE = ('Reference (the fluid_flow_3d case, planar flow): the shear rate of the local stress G (H/2 - d) at '
               'each wall distance d integrated across the channel; error = max(|u - u_ref| / u_ref(centre), |u_y| / '
               'u_ref(centre), |mu_eff - mu_eff,ref| / max mu_eff,ref) at the cell centres')
MODEL_CASES = (
    SelfTestCase(
        name='fluid_power_law_channel', label='Laminar flow: power-law fluid in a channel',
        description=(f"laminar_flow with viscosity_model 'power_law' (n = {_POWER_INDEX:g}, K = {_POWER_K:.4g} Pa s^n, "
                     f'capped at the material viscosity; relaxation_time {_POWER_TAU:g}, max_steps {_GNF_MAX_STEPS}) '
                     f'in a {_channel_text(_SHORT_CHANNEL_CELLS)}, G = {_POWER_G:.4g} N/m^3. {_QUADRATURE}; tolerance '
                     f'{_GNF_TOLERANCE:g}. The Newtonian peak (details) shows the model matters.'),
        specs=_channel_specs('Self-test: power-law channel (laminar flow)', _POWER_G,
                             {'relaxation_time': _POWER_TAU, 'max_steps': _GNF_MAX_STEPS,
                              'viscosity_model': 'power_law', 'consistency_index': _POWER_K,
                              'flow_index': _POWER_INDEX}, _SHORT_CHANNEL_CELLS),
        check=_gnf_check(_POWER_G, _power_viscosity, _GNF_TOLERANCE, _SHORT_CHANNEL_HEIGHT)),
    SelfTestCase(
        name='fluid_carreau_channel', label='Laminar flow: Carreau fluid in a channel',
        description=(f"laminar_flow with viscosity_model 'carreau' (mu0 = the material viscosity, mu_inf = "
                     f'{_CARREAU_MU_INF:.4g} Pa s, lambda = {_CARREAU_TIME:.4g} s, n = {_CARREAU_INDEX:g}; '
                     f'relaxation_time {_CARREAU_TAU:g}) in a {_CHANNEL_TEXT}, G = {_CARREAU_G:.4g} N/m^3. '
                     f'{_QUADRATURE}; tolerance {_GNF_TOLERANCE:g}.'),
        specs=_channel_specs('Self-test: Carreau channel (laminar flow)', _CARREAU_G,
                             {'relaxation_time': _CARREAU_TAU, 'max_steps': _GNF_MAX_STEPS,
                              'viscosity_model': 'carreau', 'carreau_time': _CARREAU_TIME,
                              'viscosity_infinity': _CARREAU_MU_INF, 'flow_index': _CARREAU_INDEX}),
        check=_gnf_check(_CARREAU_G, _carreau_viscosity, _GNF_TOLERANCE)),
    SelfTestCase(
        name='fluid_bingham_channel', label='Laminar flow: Bingham (Papanastasiou) fluid in a channel',
        description=(f"laminar_flow with viscosity_model 'bingham' (mu_p = the material viscosity, tau_y = "
                     f'{_BINGHAM_YIELD:.4g} Pa, m = {_BINGHAM_M:.4g} s; relaxation_time {_BINGHAM_TAU:g}) in a '
                     f'{_CHANNEL_TEXT}, G = {_BINGHAM_G:.4g} N/m^3 (wall stress 2.4 tau_y: a plug over the middle '
                     f'~40 % of the channel). {_QUADRATURE}; tolerance {_BINGHAM_TOLERANCE:g} (the regularised yield '
                     'transition over a few cells).'),
        specs=_channel_specs('Self-test: Bingham channel (laminar flow)', _BINGHAM_G,
                             {'relaxation_time': _BINGHAM_TAU, 'max_steps': _GNF_MAX_STEPS,
                              'viscosity_model': 'bingham', 'yield_stress': _BINGHAM_YIELD,
                              'regularisation_time': _BINGHAM_M}),
        check=_gnf_check(_BINGHAM_G, _bingham_viscosity, _BINGHAM_TOLERANCE)),
    SelfTestCase(
        name='fluid_smagorinsky_channel', label='Laminar flow: Smagorinsky eddy viscosity in a channel',
        description=(f"laminar_flow with turbulence_model 'les_smagorinsky' (C_s = {_SMAGORINSKY_CONSTANT:g}, "
                     f'relaxation_time {_TURBULENT_TAU:g}) in a {_channel_text(_SHORT_CHANNEL_CELLS)}, G = '
                     f'{_TURBULENT_GRADIENT:.4g} N/m^3 (3e-5 in lattice units). A steady laminar channel tests the '
                     f'closure only: the eddy viscosity (C_s dx)^2 |S| from the local non-equilibrium stress. {_QUADRATURE} with (mu + rho l^2 g) g = '
                     f'G (H/2 - d); tolerance {_TURBULENT_TOLERANCE:g}.'),
        specs=_channel_specs('Self-test: Smagorinsky channel (laminar flow)', _TURBULENT_GRADIENT,
                             {'relaxation_time': _TURBULENT_TAU, 'turbulence_model': 'les_smagorinsky',
                              'smagorinsky_constant': _SMAGORINSKY_CONSTANT}, _SHORT_CHANNEL_CELLS),
        check=_eddy_check(_smagorinsky_length, height=_SHORT_CHANNEL_HEIGHT)),
    SelfTestCase(
        name='fluid_mixing_length_channel', label='Laminar flow: mixing-length (RANS) channel',
        description=(f"laminar_flow with turbulence_model 'mixing_length' (l = {_KARMAN:g} d, no cap; relaxation_time "
                     f'{_TURBULENT_TAU:g}) in a {_CHANNEL_TEXT}, G = {_TURBULENT_GRADIENT:.4g} N/m^3. Tests the wall '
                     'distance of the cell centres (halfway walls on the wall faces: d = 0.5 dx in the first cell; '
                     f'periodic x wrapped) and the eddy viscosity l^2 |S|. {_QUADRATURE}; tolerance '
                     f'{_TURBULENT_TOLERANCE:g}.'),
        specs=_channel_specs('Self-test: mixing-length channel (laminar flow)', _TURBULENT_GRADIENT,
                             {'relaxation_time': _TURBULENT_TAU, 'turbulence_model': 'mixing_length'}),
        check=_eddy_check(_mixing_length)),
    SelfTestCase(
        name='fluid_mixing_length_bouzidi', label='Laminar flow: mixing-length channel between drawn walls (Bouzidi)',
        description=(f"laminar_flow with turbulence_model 'mixing_length' (l = {_KARMAN:g} d) and "
                     f'conformal_boundaries: the {_TURBULENT_HEIGHT * 1e3:g} mm channel between solid rectangles '
                     f'drawn below y = {_DRAWN_LO * 1e3:g} mm and above y = {_DRAWN_HI * 1e3:g} mm of an '
                     f'{_DRAWN_WINDOW * 1e3:g} mm window ({_TURBULENT_CELL * 1e3:g} mm cells, periodic x, the walls '
                     '0.2 / 0.8 cells from the nearest fluid centres), relaxation_time '
                     f'{_TURBULENT_TAU:g}, G = {_TURBULENT_GRADIENT:.4g} N/m^3. Tests the wall distance to the '
                     'interpolated wall position (wall points at the Bouzidi fractions) with the closure. '
                     f'{_QUADRATURE} on the drawn channel, solid cells against 0; tolerance {_DRAWN_TOLERANCE:g} '
                     '(Bouzidi slip beside the closure error).'),
        specs=_drawn_specs, check=_eddy_check(_mixing_length, _DRAWN_LO, _DRAWN_TOLERANCE)),
    SelfTestCase(
        name='fluid_k_epsilon_log_law', label='Laminar flow: k-epsilon log law in a turbulent channel (RANS)',
        description=(f"laminar_flow with turbulence_model 'k_epsilon' (standard constants, equilibrium wall functions "
                     f'on the wall faces) in a 2 x {2 * _KE_HALF} channel of {_KE_CELL * 1e3:g} mm cells (periodic x, '
                     f'walls on y), Re_tau = {_KE_RE_TAU:g} (relaxation_time 0.5 + {3 * _KE_NU_LATTICE:.3g}: the '
                     f'molecular viscosity alone is below the lattice limit), body force G = {_KE_GRADIENT:.4g} '
                     'N/m^3, started from the log-law profile, stationary march (mixing-length stage, then '
                     f'k-epsilon; max_steps {_KE_MAX_STEPS} per stage, where both stop). Reference: u_tau = '
                     f'sqrt(G h / rho) and the log law u+ = ln(y+) / {_KE_KAPPA:g} + {_KE_B:g} over the first '
                     f'{_KE_LOG_CELLS} cells from each wall. error = max |u+ / u+_log - 1| (and the cross flow); '
                     f'tolerance {_KE_TOLERANCE:g}. Not in the parity set (two long marches).'),
        specs=_ke_specs, check=_check_ke),
    SelfTestCase(
        name='fluid_brinkman_channel', label='Laminar flow: Brinkman channel (porous medium)',
        description=(f'laminar_flow with a porous_medium on the whole channel (K = {_BRINKMAN_K:.4g} m^2 = 8 dx^2, '
                     f'porosity {_BRINKMAN_POROSITY:g}, no Forchheimer term) in a {_CHANNEL_TEXT}, relaxation_time 1, '
                     f'G = {_BRINKMAN_G:.4g} N/m^3 (2e-4 lattice). Exact (Guo-Zhao, mu_eff = mu): u = g K / nu (1 - '
                     'cosh(r (y - H/2)) / cosh(r H/2)), r = sqrt(eps / K). error = max(|u - u_ref| / u_ref(centre), '
                     f'|u_y| / u_ref(centre)); tolerance {_BRINKMAN_TOLERANCE:g}.'),
        specs=_brinkman_specs, check=_check_brinkman),
    SelfTestCase(
        name='fluid_darcy_forchheimer', label='Laminar flow: uniform Darcy-Forchheimer flow (porous medium)',
        description=(f'laminar_flow in a fully periodic 4 x 4 square of {_TURBULENT_CELL * 1e3:g} mm cells filled with '
                     f'a porous_medium (K = {_FORCHHEIMER_K:.4g} m^2, porosity {_FORCHHEIMER_POROSITY:g}, c_F = '
                     f'{_FORCHHEIMER_C:g}), body force {_FORCHHEIMER_G:.4g} N/m^3 along x. Exact: mu / K u + rho c_F / '
                     'sqrt(K) u^2 = G (uniform flow; the porosity cancels). error = max(|u_x - u| / u, |u_y| / u); '
                     f'tolerance {_FORCHHEIMER_TOLERANCE:g}.'),
        specs=_forchheimer_specs, check=_check_forchheimer),
    SelfTestCase(
        name='fluid_anisotropic_porous', label='Laminar flow: anisotropic Darcy-Forchheimer flow (porous medium)',
        description=(f'laminar_flow in a fully periodic 4 x 4 square of {_TURBULENT_CELL * 1e3:g} mm cells filled with '
                     f'a porous_medium of diagonal permeability (K_x, K_y) = (4, 0.5) dx^2, porosity '
                     f'{_FORCHHEIMER_POROSITY:g}, c_F = {_ANISOTROPIC_C:g}, body force ({_ANISOTROPIC_G[0]:.4g}, '
                     f'{_ANISOTROPIC_G[1]:.4g}) N/m^3. Exact: (nu / K_a + c_F / sqrt(K) |u|) u_a = g_a with K = '
                     'sqrt(K_x K_y) (uniform flow; |u| by bisection): the flow turns towards the more permeable axis. '
                     f'error = max |u_a - u_a,ref| / |u_ref|; tolerance {_ANISOTROPIC_TOLERANCE:g}.'),
        specs=_anisotropic_specs, check=_check_anisotropic),
)


# run only inside fluid_models_cpu_gpu (both backends), not as cases of their own
_PARITY_NAMES = ('fluid_power_law_channel', 'fluid_smagorinsky_channel', 'fluid_mixing_length_bouzidi',
                 'fluid_brinkman_channel', 'fluid_anisotropic_porous')


def _models_parity_case():
    """backend_parity_case of the cheaper model cases (numpy twin of the model step on the cpu)."""
    case = backend_parity_case('fluid_models_cpu_gpu', 'Laminar flow models: CPU backend vs GPU',
                               cases_named(MODEL_CASES, *_PARITY_NAMES), max_wall_time=1800.0)
    return dataclasses.replace(case, description=(
        f"The laminar_flow model cases {', '.join(_PARITY_NAMES)} on solver_defaults.backend cpu (numpy twin of the model "
        'step: local relaxation, Bouzidi links, porous macros) and gpu: each case\'s check grades the cpu runs and its '
        f'measured value must match the gpu run within a relative {PARITY_TOLERANCE:g}. Without a usable GPU only the '
        'cpu checks count.'))


MODEL_SELFTEST_CASES = (*(case for case in MODEL_CASES if case.name not in _PARITY_NAMES), _models_parity_case())
