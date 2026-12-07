"""Analytic self-tests of fluid_flow_3d (D3Q19 lattice Boltzmann): force- and pressure-driven Poiseuille channels, a
sliding wall along z (Couette), the rectangular duct (Fourier series), plug flow between slip faces from a velocity
inlet to a pressure outlet, the turbulence closures (Smagorinsky, mixing length) and the non-Newtonian viscosities
(power law, Carreau, Bingham) in a channel against a quadrature of the stress balance, the phase field (Laplace
pressure of a drop, two-layer Couette flow with a viscosity contrast; with a water / air density ratio: a hydrostatic
column, a standing gravity wave against the linear dispersion relation, a sessile drop's contact angle), porous media
(Brinkman channel, uniform Darcy-Forchheimer flow, isotropic and anisotropic), and their cpu-vs-gpu parity; registered
by definition3d.register."""
import dataclasses
import math

import numpy as np

from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from ..em.selftests_backend import PARITY_TOLERANCE, backend_parity_case

FLUID_3D_TYPE_NAME = 'fluid_flow_3d'   # = definition3d.FLUID_3D_TYPE_NAME (selftests never import the definition)
FLUID = 'fluid'
RUN = 'run'
CELL = 1e-6                    # m, uniform cubic cells
VISCOSITY = 1e-3               # Pa s
DENSITY = 1000.0               # kg/m^3
PEAK_VELOCITY = 5e-3           # m/s (lattice Mach ~1.4e-3 at relaxation_time 1)
STEADY_SETTINGS = {'tolerance': 1e-6}
_CHANNEL_HEIGHT = 10e-6        # m (10 cells along y)
_CHANNEL_GRADIENT = 8.0 * VISCOSITY * PEAK_VELOCITY / _CHANNEL_HEIGHT ** 2   # N/m^3: u_max = G H^2 / (8 mu)
_FORCE_BOX = (4e-6, _CHANNEL_HEIGHT, 4e-6)
_FORCE_TOLERANCE = 1e-3        # TRT 3/16 halfway walls: exact parabola at the cell centres (~1e-6 expected)
_PRESSURE_BOX = (30e-6, _CHANNEL_HEIGHT, 2e-6)
_PRESSURE_DROP = _CHANNEL_GRADIENT * _PRESSURE_BOX[0]
_PRESSURE_TOLERANCE = 2e-2     # anti-bounce-back faces with the TRT shear term (laminar_flow: ~1e-2) and the lattice
                               # compressibility (density deviation ~1e-3)
_COUETTE_BOX = (4e-6, _CHANNEL_HEIGHT, 4e-6)
_COUETTE_TOLERANCE = 1e-3      # linear profile: exact with halfway moving walls
_DUCT_BOX = (4e-6, 12e-6, 12e-6)
_DUCT_TOLERANCE = 2e-2         # second-order bounce-back in the duct corners (12 cells per side)
_PLUG_BOX = (12e-6, 4e-6, 4e-6)
_PLUG_TOLERANCE = 1e-4         # uniform flow is a fixed point of correct face rules: float32 noise only


def liquid(selection=('all',), **extra):
    return MaterialSpec('liquid', properties={'viscosity': VISCOSITY, 'rho': DENSITY, **extra},
                        selection=list(selection))


def box_model(title, box, features, materials=None, settings=None, study=None, cell=CELL):
    """Stationary fluid_flow_3d model in a box (size_x, size_y, size_z) of uniform cubic cells (no PML)."""
    return ModelSpec(
        title=title,
        domain=DomainSpec(size_x=box[0], size_y=box[1], size_z=box[2]),
        materials=list(materials or [liquid()]),
        physics=[PhysicsSpec(FLUID, FLUID_3D_TYPE_NAME, settings=dict(settings or STEADY_SETTINGS),
                             features=list(features))],
        mesh=MeshSpec(mode='uniform', dx=cell),
        study=study or StudySpec(type=STATIONARY_STUDY))


def volume(results, component):
    """(float64 values (wx, wy, wz), (x, y, z) centres) of a fluid field."""
    data = results.volume(f'{FLUID}.{component}')
    return np.asarray(data.values, dtype=np.float64), tuple(np.asarray(axis, dtype=np.float64) for axis in data.centres)


def poiseuille(y, gradient, height, viscosity=VISCOSITY):
    return gradient / (2.0 * viscosity) * y * (height - y)


def channel_errors(results, expected_x, scale):
    """{u_x, u_y, u_z: max deviation / scale} of a flow along x with u_x = expected_x(y) in every cell."""
    velocity_x, (_, y, _) = volume(results, 'u_x')
    errors = {'u_x': float(np.max(np.abs(velocity_x - expected_x(y)[None, :, None]))) / scale}
    for component in ('u_y', 'u_z'):
        values, _ = volume(results, component)
        errors[component] = float(np.max(np.abs(values))) / scale
    return errors, velocity_x


def periodic_channel_features(force=(_CHANNEL_GRADIENT, 0.0, 0.0)):
    return [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
            FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
            FeatureSpec('walls', 'wall', ['y_lo', 'y_hi']),
            FeatureSpec('drive', 'body_force', ['all'], {'f_x': force[0], 'f_y': force[1], 'f_z': force[2]})]


# ---- force-driven channel ----
def _force_specs():
    return {RUN: box_model('Self-test: force-driven Poiseuille channel (3D flow)', _FORCE_BOX,
                           periodic_channel_features())}


def _check_force(results_by_name):
    errors, velocity_x = channel_errors(results_by_name[RUN],
                                        lambda y: poiseuille(y, _CHANNEL_GRADIENT, _CHANNEL_HEIGHT), PEAK_VELOCITY)
    return {'measured': float(np.max(velocity_x)), 'expected': PEAK_VELOCITY * (1.0 - (CELL / _CHANNEL_HEIGHT) ** 2),
            'error': max(errors.values()), 'tolerance': _FORCE_TOLERANCE, 'details': {'errors': errors}}


# ---- pressure-driven channel ----
def _pressure_specs():
    return {RUN: box_model('Self-test: pressure-driven Poiseuille channel (3D flow)', _PRESSURE_BOX, [
        FeatureSpec('inlet', 'pressure', ['x_lo'], {'pressure': _PRESSURE_DROP}),
        FeatureSpec('outlet', 'pressure', ['x_hi'], {'pressure': 0.0}),
        FeatureSpec('walls', 'wall', ['y_lo', 'y_hi']),
        FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi'])])}


def _check_pressure(results_by_name):
    results = results_by_name[RUN]
    errors, velocity_x = channel_errors(results, lambda y: poiseuille(y, _CHANNEL_GRADIENT, _CHANNEL_HEIGHT),
                                        PEAK_VELOCITY)
    pressure, (x, _, _) = volume(results, 'pressure')
    expected_pressure = _PRESSURE_DROP * (1.0 - x / _PRESSURE_BOX[0])
    errors['pressure'] = float(np.max(np.abs(pressure - expected_pressure[:, None, None]))) / _PRESSURE_DROP
    flow_rate = float(np.mean(np.sum(velocity_x, axis=1))) * CELL   # per m of depth, mean over x and z
    expected_rate = _PRESSURE_DROP * _CHANNEL_HEIGHT ** 3 / (12.0 * VISCOSITY * _PRESSURE_BOX[0])
    return {'measured': flow_rate, 'expected': expected_rate, 'error': max(errors.values()),
            'tolerance': _PRESSURE_TOLERANCE, 'details': {'errors': errors}}


# ---- sliding wall along z ----
def _couette_specs():
    return {RUN: box_model('Self-test: wall sliding along z (3D Couette flow)', _COUETTE_BOX, [
        FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
        FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
        FeatureSpec('fixed', 'wall', ['y_lo']),
        FeatureSpec('moving', 'wall', ['y_hi'], {'velocity_x': 0.0, 'velocity_y': 0.0, 'velocity_z': PEAK_VELOCITY})])}


def _check_couette(results_by_name):
    results = results_by_name[RUN]
    velocity_z, (_, y, _) = volume(results, 'u_z')
    expected = PEAK_VELOCITY * y / _COUETTE_BOX[1]
    errors = {'u_z': float(np.max(np.abs(velocity_z - expected[None, :, None]))) / PEAK_VELOCITY}
    for component in ('u_x', 'u_y'):
        values, _ = volume(results, component)
        errors[component] = float(np.max(np.abs(values))) / PEAK_VELOCITY
    return {'measured': float(np.mean(velocity_z)), 'expected': 0.5 * PEAK_VELOCITY, 'error': max(errors.values()),
            'tolerance': _COUETTE_TOLERANCE, 'details': {'errors': errors}}


# ---- rectangular duct ----
def duct_profile(y, z, gradient, width, height, viscosity=VISCOSITY, terms=60):
    """Fully developed u_x(y, z) in a duct 0 < y < width, 0 < z < height under the force density gradient (Fourier
    series in y, cosh in z)."""
    a, b = 0.5 * width, 0.5 * height
    yc, zc = y[:, None] - a, z[None, :] - b
    total = np.zeros((y.size, z.size))
    for n in range(1, 2 * terms, 2):
        k = n * math.pi / (2.0 * a)
        total += ((-1.0) ** ((n - 1) // 2) / n ** 3 * (1.0 - np.cosh(k * zc) / math.cosh(k * b)) * np.cos(k * yc))
    return 16.0 * gradient * a * a / (viscosity * math.pi ** 3) * total


def _duct_gradient():
    """Force density giving a duct centre speed PEAK_VELOCITY."""
    centre = duct_profile(np.array([0.5 * _DUCT_BOX[1]]), np.array([0.5 * _DUCT_BOX[2]]), 1.0, _DUCT_BOX[1],
                          _DUCT_BOX[2])
    return PEAK_VELOCITY / float(centre[0, 0])


def _duct_specs():
    return {RUN: box_model('Self-test: rectangular duct (3D flow, Fourier series)', _DUCT_BOX, [
        FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
        FeatureSpec('walls', 'wall', ['y_lo', 'y_hi', 'z_lo', 'z_hi']),
        FeatureSpec('drive', 'body_force', ['all'], {'f_x': _duct_gradient(), 'f_y': 0.0, 'f_z': 0.0})])}


def _check_duct(results_by_name):
    results = results_by_name[RUN]
    velocity_x, (_, y, z) = volume(results, 'u_x')
    expected = duct_profile(y, z, _duct_gradient(), _DUCT_BOX[1], _DUCT_BOX[2])
    errors = {'u_x': float(np.max(np.abs(velocity_x - expected[None]))) / PEAK_VELOCITY}
    for component in ('u_y', 'u_z'):
        values, _ = volume(results, component)
        errors[component] = float(np.max(np.abs(values))) / PEAK_VELOCITY
    return {'measured': float(np.mean(velocity_x)), 'expected': float(np.mean(expected)),
            'error': max(errors.values()), 'tolerance': _DUCT_TOLERANCE, 'details': {'errors': errors}}


# ---- plug flow between slip faces ----
def _plug_specs():
    return {RUN: box_model('Self-test: plug flow between slip faces (3D flow)', _PLUG_BOX, [
        FeatureSpec('inlet', 'inlet_velocity', ['x_lo'], {'velocity': PEAK_VELOCITY}),
        FeatureSpec('outlet', 'pressure', ['x_hi'], {'pressure': 0.0}),
        FeatureSpec('slip', 'slip_wall', ['y_lo', 'y_hi', 'z_lo', 'z_hi']),
        FeatureSpec('start', 'initial_velocity', ['all'],
                    {'u_x': PEAK_VELOCITY, 'u_y': 0.0, 'u_z': 0.0, 'pressure': 0.0})])}


def _check_plug(results_by_name):
    results = results_by_name[RUN]
    velocity_x, _ = volume(results, 'u_x')
    errors = {'u_x': float(np.max(np.abs(velocity_x - PEAK_VELOCITY))) / PEAK_VELOCITY}
    for component in ('u_y', 'u_z'):
        values, _ = volume(results, component)
        errors[component] = float(np.max(np.abs(values))) / PEAK_VELOCITY
    pressure, _ = volume(results, 'pressure')
    errors['pressure'] = float(np.max(np.abs(pressure))) / (DENSITY * PEAK_VELOCITY ** 2)
    return {'measured': float(np.mean(velocity_x)), 'expected': PEAK_VELOCITY, 'error': max(errors.values()),
            'tolerance': _PLUG_TOLERANCE, 'details': {'errors': errors}}


# ---- turbulence closures: channels against a quadrature of the local stress balance ----
def shear_channel_profile(y, gradient, height, strain_rate, points=20001):
    """u(y) of a fully developed channel flow 0 < y < height driven by the force density gradient, for a fluid whose
    shear rate at the local shear stress s = gradient (height / 2 - d) and wall distance d is strain_rate(s, d) [1/s]
    (arrays): u(d) = integral_0^d strain_rate dd' (trapezoid on `points` nodes, symmetric about the centre)."""
    fine = np.linspace(0.0, 0.5 * height, points)
    rate = strain_rate(gradient * (0.5 * height - fine), fine)
    half_profile = np.concatenate(([0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(fine))))
    return np.interp(np.minimum(y, height - y), fine, half_profile)


def eddy_strain_rate(stress, length, viscosity=VISCOSITY, density=DENSITY):
    """Shear rate of (viscosity + density length^2 rate) rate = stress (eddy viscosity l^2 |S|, |S| = the shear rate of
    a simple shear), in the cancellation-free root form."""
    return 2.0 * stress / (viscosity + np.sqrt(viscosity ** 2 + 4.0 * density * length ** 2 * stress))


_KARMAN = 0.41                  # = solver3d.KARMAN_CONSTANT
_TURBULENT_CELL = 1e-3          # m
_TURBULENT_TAU = 0.55           # low tau: eddy and molecular viscosity comparable at a small lattice Mach number
_TURBULENT_HEIGHT = 16 * _TURBULENT_CELL
_TURBULENT_BOX = (4 * _TURBULENT_CELL, _TURBULENT_HEIGHT, 4 * _TURBULENT_CELL)
_TURBULENT_DT = (_TURBULENT_TAU - 0.5) * _TURBULENT_CELL ** 2 * DENSITY / (3.0 * VISCOSITY)   # s, dt_lbm
_TURBULENT_GRADIENT = 3e-5 * DENSITY * _TURBULENT_CELL / _TURBULENT_DT ** 2   # N/m^3 (3e-5 in lattice units)
_SMAGORINSKY_CONSTANT = 1.0     # large on purpose: the eddy viscosity reaches ~0.6 x the molecular one at the walls
_TURBULENT_TOLERANCE = 3e-2     # second order in dx at 16 cells across (the closure's |S| from the lattice stress)


def _smagorinsky_length(distance):
    return np.full_like(distance, _SMAGORINSKY_CONSTANT * _TURBULENT_CELL)


def _mixing_length(distance):
    return _KARMAN * distance


def _turbulent_specs(title, settings):
    def specs():
        return {RUN: box_model(title, _TURBULENT_BOX, periodic_channel_features((_TURBULENT_GRADIENT, 0.0, 0.0)),
                               settings={'tolerance': 1e-6, 'relaxation_time': _TURBULENT_TAU, **settings},
                               cell=_TURBULENT_CELL)}
    return specs


def _turbulent_check(length_of_distance):
    """Velocity profile (u_x, u_y = u_z = 0) and effective viscosity of a channel with an eddy viscosity l(d)^2 |S|
    against the quadrature reference."""
    def strain_rate(stress, distance):
        return eddy_strain_rate(stress, length_of_distance(distance))

    def expected_profile(y):
        return shear_channel_profile(y, _TURBULENT_GRADIENT, _TURBULENT_HEIGHT, strain_rate)

    def check(results_by_name):
        results = results_by_name[RUN]
        peak = float(expected_profile(np.array([0.5 * _TURBULENT_HEIGHT]))[0])
        errors, velocity_x = channel_errors(results, expected_profile, peak)
        effective, (_, y, _) = volume(results, 'effective_viscosity')
        distance = np.minimum(y, _TURBULENT_HEIGHT - y)
        stress = _TURBULENT_GRADIENT * (0.5 * _TURBULENT_HEIGHT - distance)
        expected_viscosity = VISCOSITY + DENSITY * length_of_distance(distance) ** 2 * strain_rate(stress, distance)
        errors['effective_viscosity'] = float(np.max(np.abs(effective - expected_viscosity[None, :, None]))
                                              / np.max(expected_viscosity))
        laminar_peak = _TURBULENT_GRADIENT * _TURBULENT_HEIGHT ** 2 / (8.0 * VISCOSITY)
        return {'measured': float(np.max(velocity_x)), 'expected': peak, 'error': max(errors.values()),
                'tolerance': _TURBULENT_TOLERANCE, 'details': {'errors': errors, 'laminar_peak': laminar_peak}}
    return check


_TURBULENT_TEXT = (f'{_TURBULENT_BOX[0] * 1e3:g} x {_TURBULENT_BOX[1] * 1e3:g} x {_TURBULENT_BOX[2] * 1e3:g} mm box of '
                   f'{_TURBULENT_CELL * 1e3:g} mm cells (viscosity {VISCOSITY:g} Pa s, density {DENSITY:g} kg/m^3, '
                   f'relaxation_time {_TURBULENT_TAU:g}), periodic x and z, walls on y, body force G = '
                   f'{_TURBULENT_GRADIENT:.4g} N/m^3 (3e-5 in lattice units), stationary march')
_TURBULENT_REFERENCE = ('Reference: the stress balance (mu + rho l^2 g) g = G (H/2 - d) solved for the shear rate g '
                        'at each wall distance d and integrated across the channel (quadrature); error = max(|u - '
                        'u_ref| / u_ref(centre), |u_y|, |u_z| / u_ref(centre), |mu_eff - mu_eff,ref| / max mu_eff,ref) '
                        f'at the cell centres; tolerance {_TURBULENT_TOLERANCE:g}. The laminar peak (details) shows the '
                        'closure matters (well above the reference).')


# ---- generalized Newtonian (non-Newtonian) channels ----
def rate_of_stress(stress, viscosity_of_rate, iterations=200):
    """Shear rate g >= 0 with viscosity_of_rate(g) g = stress (arrays; mu(g) g increasing): bracket by doubling, then
    bisection."""
    stress = np.asarray(stress, dtype=np.float64)
    low, high = np.zeros_like(stress), np.ones_like(stress)
    for _ in range(400):
        short = viscosity_of_rate(high) * high < stress
        if not short.any():
            break
        high = np.where(short, 2.0 * high, high)
    else:
        raise ValueError('rate_of_stress: no bracket (viscosity_of_rate(g) g does not reach the stress)')
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        below = viscosity_of_rate(middle) * middle < stress
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    return 0.5 * (low + high)


def _lattice_dt(relaxation_time, viscosity=VISCOSITY, cell=_TURBULENT_CELL):
    """dt_lbm [s] of the material viscosity at relaxation_time."""
    return (relaxation_time - 0.5) * cell ** 2 * DENSITY / (3.0 * viscosity)


def power_law_viscosity(rate, consistency, index, cap):
    with np.errstate(divide='ignore'):
        return np.minimum(consistency * np.maximum(rate, 1e-300) ** (index - 1.0), cap)


def carreau_viscosity(rate, mu0, mu_inf, time_constant, index):
    return mu_inf + (mu0 - mu_inf) * (1.0 + (time_constant * rate) ** 2) ** (0.5 * (index - 1.0))


def bingham_viscosity(rate, plastic, yield_stress, regularisation):
    x = regularisation * rate
    with np.errstate(divide='ignore', invalid='ignore'):
        regularised = np.where(x > 1e-8, -np.expm1(-x) / np.where(rate > 0.0, rate, 1.0),
                               regularisation * (1.0 - 0.5 * x))
    return plastic + yield_stress * regularised


# lattice choices (cells of _TURBULENT_CELL, H = 16 cells, density DENSITY, material viscosity VISCOSITY): wall tau+
# ~0.59, lattice peaks ~0.02 - 0.04
_GNF_MAX_STEPS = 60000          # the auto step limit assumes the material viscosity (the cap / mu0): thinning is slower
_GNF_TOLERANCE = 3e-2
_BINGHAM_TOLERANCE = 5e-2       # the yield transition (regularised) spans a few cells
_POWER_TAU = 1.0                # the cap (material viscosity) at tau 1
_POWER_DT = _lattice_dt(_POWER_TAU)
_POWER_INDEX = 0.5
_POWER_K = 3.67e-3 * DENSITY * _TURBULENT_CELL ** 2 / _POWER_DT ** (2.0 - _POWER_INDEX)   # Pa s^n (3.67e-3 lattice)
_POWER_G = 5.6e-5 * DENSITY * _TURBULENT_CELL / _POWER_DT ** 2                           # N/m^3 (5.6e-5 lattice)
_CARREAU_TAU = 1.0              # mu0 (material viscosity) at tau 1
_CARREAU_DT = _lattice_dt(_CARREAU_TAU)
_CARREAU_INDEX = 0.4
_CARREAU_TIME = 2000.0 * _CARREAU_DT                                                    # s (2000 lattice steps)
_CARREAU_MU_INF = 0.01 * DENSITY * _TURBULENT_CELL ** 2 / _CARREAU_DT                    # Pa s (nu_inf 0.01 lattice)
_CARREAU_G = 4.5e-5 * DENSITY * _TURBULENT_CELL / _CARREAU_DT ** 2
_BINGHAM_TAU = 0.56             # plastic viscosity (material) at nu 0.02 lattice
_BINGHAM_DT = _lattice_dt(_BINGHAM_TAU)
_BINGHAM_YIELD = 1e-4 * DENSITY * _TURBULENT_CELL ** 2 / _BINGHAM_DT ** 2                # Pa (1e-4 lattice)
_BINGHAM_M = 1000.0 * _BINGHAM_DT                                                       # s (1000 lattice steps)
_BINGHAM_G = 3e-5 * DENSITY * _TURBULENT_CELL / _BINGHAM_DT ** 2                         # wall stress 2.4 x yield


def _gnf_specs(title, gradient, settings):
    def specs():
        return {RUN: box_model(title, _TURBULENT_BOX, periodic_channel_features((gradient, 0.0, 0.0)),
                               settings={'tolerance': 1e-6, **settings}, cell=_TURBULENT_CELL)}
    return specs


def _gnf_check(gradient, viscosity_of_rate, tolerance):
    """Velocity profile and effective viscosity of a generalized Newtonian channel against the quadrature of the shear
    rate of the local stress."""
    def strain_rate(stress, distance):
        return rate_of_stress(stress, viscosity_of_rate)

    def expected_profile(y):
        return shear_channel_profile(y, gradient, _TURBULENT_HEIGHT, strain_rate, points=4001)

    def check(results_by_name):
        results = results_by_name[RUN]
        peak = float(expected_profile(np.array([0.5 * _TURBULENT_HEIGHT]))[0])
        errors, velocity_x = channel_errors(results, expected_profile, peak)
        effective, (_, y, _) = volume(results, 'effective_viscosity')
        stress = gradient * np.abs(0.5 * _TURBULENT_HEIGHT - y)
        expected_viscosity = viscosity_of_rate(rate_of_stress(stress, viscosity_of_rate))
        errors['effective_viscosity'] = float(np.max(np.abs(effective - expected_viscosity[None, :, None]))
                                              / np.max(expected_viscosity))
        newtonian_peak = gradient * _TURBULENT_HEIGHT ** 2 / (8.0 * VISCOSITY)
        return {'measured': float(np.max(velocity_x)), 'expected': peak, 'error': max(errors.values()),
                'tolerance': tolerance, 'details': {'errors': errors, 'newtonian_peak': newtonian_peak}}
    return check


def _power_viscosity(rate):
    return power_law_viscosity(rate, _POWER_K, _POWER_INDEX, VISCOSITY)


def _carreau_viscosity(rate):
    return carreau_viscosity(rate, VISCOSITY, _CARREAU_MU_INF, _CARREAU_TIME, _CARREAU_INDEX)


def _bingham_viscosity(rate):
    return bingham_viscosity(rate, VISCOSITY, _BINGHAM_YIELD, _BINGHAM_M)


_GNF_TEXT = (f'{_TURBULENT_BOX[0] * 1e3:g} x {_TURBULENT_BOX[1] * 1e3:g} x {_TURBULENT_BOX[2] * 1e3:g} mm box of '
             f'{_TURBULENT_CELL * 1e3:g} mm cells (material viscosity {VISCOSITY:g} Pa s, density {DENSITY:g} kg/m^3), '
             f'periodic x and z, walls on y, body force along x, stationary march (max_steps {_GNF_MAX_STEPS})')
_GNF_REFERENCE = ('Reference: the shear rate of the local stress G (H/2 - d) (mu(g) g = s by bisection) integrated '
                  'across the channel; error = max(|u - u_ref| / u_ref(centre), |u_y|, |u_z| / u_ref(centre), |mu_eff - '
                  'mu_eff,ref| / max mu_eff,ref) at the cell centres. The Newtonian peak (details) shows the model '
                  'matters.')

# ---- phase field (density matched): Laplace drop, two-layer Couette flow ----
_PHASE_CELL = 1e-4             # m
_PHASE_WIDTH = 4.0             # interface_width [cells]
_PHASE_MASS_TOLERANCE = 1e-4   # relative change of sum(phi): conservative face fluxes, float32 rounding only
_LAPLACE_CELLS = 24            # periodic cube
_LAPLACE_RADIUS = 7.0          # cells
_LAPLACE_DT = _lattice_dt(1.0, cell=_PHASE_CELL)
_LAPLACE_SIGMA = 0.01 * DENSITY * _PHASE_CELL ** 3 / _LAPLACE_DT ** 2   # N/m (0.01 in lattice units)
_LAPLACE_STEPS = 2000
_LAPLACE_TOLERANCE = 5e-2      # diffuse interface (W / R ~ 0.6) and the radius from the phase volume
_LAYER_CELLS = (4, 16, 4)
_LAYER_RATIO = 4.0             # second_viscosity / material viscosity
_LAYER_DT = _lattice_dt(1.0, viscosity=_LAYER_RATIO * VISCOSITY, cell=_PHASE_CELL)   # the more viscous phase at tau 1
_LAYER_VELOCITY = 0.02 * _PHASE_CELL / _LAYER_DT   # m/s (0.02 in lattice units)
_LAYER_STEPS = 4000            # ~10 decay times of the slowest shear mode
_LAYER_TOLERANCE = 2e-2        # second order across the diffuse interface (cell-wise viscosity vs the quadrature)


def phase_box_model(title, cells, features, settings, steps, dt):
    """Transient fluid_flow_3d phase-field model in a box of cells x _PHASE_CELL (time-dependent study of steps lattice
    steps of dt)."""
    box = tuple(count * _PHASE_CELL for count in cells)
    return box_model(title, box, features,
                     settings={'time_mode': 'transient', 'multiphase': 'phase_field',
                               'interface_width': _PHASE_WIDTH, **settings},
                     study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': steps * dt}),
                     cell=_PHASE_CELL)


def tanh_phase(distance, width=_PHASE_WIDTH * _PHASE_CELL):
    """Equilibrium profile phi(distance into phase 1) of interface width `width` [m] (numpy)."""
    return 0.5 + 0.5 * np.tanh(2.0 * distance / width)


def _cell_centres(count):
    return (np.arange(count) + 0.5) * _PHASE_CELL


def _laplace_specs():
    centre = repr(0.5 * _LAPLACE_CELLS * _PHASE_CELL)
    radius = repr(_LAPLACE_RADIUS * _PHASE_CELL)
    distance = f'sqrt((x - {centre})**2 + (y - {centre})**2 + (z - {centre})**2)'
    drop = f'0.5 + 0.5 * tanh(2 * ({radius} - {distance}) / {_PHASE_WIDTH * _PHASE_CELL!r})'
    return {RUN: phase_box_model(
        'Self-test: Laplace pressure of a drop (3D phase field)', (_LAPLACE_CELLS,) * 3,
        [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
         FeatureSpec('periodic_y', 'periodic', ['y_lo', 'y_hi']),
         FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
         FeatureSpec('drop', 'initial_phase', ['all'], {'phase': drop})],
        {'surface_tension': _LAPLACE_SIGMA, 'phase_mobility': 0.05, 'second_viscosity': VISCOSITY},
        _LAPLACE_STEPS, _LAPLACE_DT)}


def _check_laplace(results_by_name):
    """Pressure jump between the inside (phi > 0.99) and the outside (phi < 0.01) against 2 sigma / R, R from the
    phase volume; and phase conservation against the start."""
    results = results_by_name[RUN]
    phase, _ = volume(results, 'phase')
    pressure, _ = volume(results, 'pressure')
    speed, _ = volume(results, 'u_abs')
    radius = (3.0 * float(np.sum(phase)) / (4.0 * math.pi)) ** (1.0 / 3.0) * _PHASE_CELL
    inside, outside = phase > 0.99, phase < 0.01
    if not inside.any() or not outside.any():
        return {'measured': math.nan, 'expected': 2.0 * _LAPLACE_SIGMA / radius, 'error': math.inf,
                'tolerance': _LAPLACE_TOLERANCE, 'details': {'phase_min': float(phase.min()),
                                                             'phase_max': float(phase.max())}}
    jump = float(np.mean(pressure[inside]) - np.mean(pressure[outside]))
    expected = 2.0 * _LAPLACE_SIGMA / radius
    centres = _cell_centres(_LAPLACE_CELLS) - 0.5 * _LAPLACE_CELLS * _PHASE_CELL
    distance = np.sqrt(centres[:, None, None] ** 2 + centres[None, :, None] ** 2 + centres[None, None, :] ** 2)
    start = float(np.sum(tanh_phase(_LAPLACE_RADIUS * _PHASE_CELL - distance)))
    errors = {'laplace': abs(jump - expected) / expected,
              'mass': abs(float(np.sum(phase)) - start) / start * _LAPLACE_TOLERANCE / _PHASE_MASS_TOLERANCE}
    return {'measured': jump, 'expected': expected, 'error': max(errors.values()), 'tolerance': _LAPLACE_TOLERANCE,
            'details': {'errors (mass scaled to the tolerance)': errors, 'radius_m': radius,
                        'peak_spurious_speed_m_per_s': float(np.max(speed)),
                        'capillary_speed_m_per_s': _LAPLACE_SIGMA / VISCOSITY}}


def _layer_phase_expression():
    middle = repr(0.5 * _LAYER_CELLS[1] * _PHASE_CELL)
    return f'0.5 + 0.5 * tanh(2 * ({middle} - y) / {_PHASE_WIDTH * _PHASE_CELL!r})'


def _layer_specs():
    return {RUN: phase_box_model(
        'Self-test: two-layer Couette flow (3D phase field, viscosity contrast)', _LAYER_CELLS,
        [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
         FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
         FeatureSpec('fixed', 'wall', ['y_lo']),
         FeatureSpec('moving', 'wall', ['y_hi'], {'velocity_x': _LAYER_VELOCITY, 'velocity_y': 0.0, 'velocity_z': 0.0}),
         FeatureSpec('layers', 'initial_phase', ['all'], {'phase': _layer_phase_expression()})],
        {'surface_tension': 0.0, 'phase_mobility': 0.02, 'second_viscosity': _LAYER_RATIO * VISCOSITY},
        _LAYER_STEPS, _LAYER_DT)}


def layered_couette_profile(y, height, velocity, viscosity_of_y, points=20001):
    """u(y) of plane Couette flow (wall at 0 fixed, at height moving at velocity) through a fluid of viscosity
    viscosity_of_y(y): uniform shear stress, u = velocity int_0^y dy / mu / int_0^H dy / mu (trapezoid quadrature)."""
    fine = np.linspace(0.0, height, points)
    inverse = 1.0 / viscosity_of_y(fine)
    integral = np.concatenate(([0.0], np.cumsum(0.5 * (inverse[1:] + inverse[:-1]) * np.diff(fine))))
    return velocity * np.interp(y, fine, integral) / integral[-1]


def _layer_viscosity(y):
    """Dynamic viscosity of the start profile: kinematic viscosity linear in phi, one density."""
    phase = tanh_phase(0.5 * _LAYER_CELLS[1] * _PHASE_CELL - y)
    return phase * VISCOSITY + (1.0 - phase) * _LAYER_RATIO * VISCOSITY


def _check_layer(results_by_name):
    results = results_by_name[RUN]
    height = _LAYER_CELLS[1] * _PHASE_CELL
    errors, velocity_x = channel_errors(
        results, lambda y: layered_couette_profile(y, height, _LAYER_VELOCITY, _layer_viscosity), _LAYER_VELOCITY)
    phase, (_, y, _) = volume(results, 'phase')
    start = float(np.sum(tanh_phase(0.5 * height - y))) * _LAYER_CELLS[0] * _LAYER_CELLS[2]
    errors['mass'] = abs(float(np.sum(phase)) - start) / start * _LAYER_TOLERANCE / _PHASE_MASS_TOLERANCE
    interface = float(np.interp(0.5, np.mean(phase, axis=(0, 2))[::-1], y[::-1]))
    single_fluid_mean = 0.5 * _LAYER_VELOCITY
    return {'measured': float(np.mean(velocity_x)), 'expected': float(np.mean(layered_couette_profile(
                y, height, _LAYER_VELOCITY, _layer_viscosity))),
            'error': max(errors.values()), 'tolerance': _LAYER_TOLERANCE,
            'details': {'errors (mass scaled to the tolerance)': errors, 'interface_y_m': interface,
                        'expected_interface_y_m': 0.5 * height, 'single_fluid_mean_m_per_s': single_fluid_mean}}


# ---- phase field with a density ratio: hydrostatic column, standing gravity wave, sessile drop ----
_HEAVY_KINEMATIC = VISCOSITY / DENSITY  # m^2/s: both phases get this kinematic viscosity (mu_2 = rho_2 nu)
_HYDRO_CELLS = (4, 32, 4)
_HYDRO_LEVEL = 20.0            # cells: the water surface (water below, air above)
_HYDRO_RATIO = 1e-3            # rho_2 / rho_1 (water / air)
_HYDRO_DT = _lattice_dt(1.0, cell=_PHASE_CELL)
_HYDRO_G = 1e-4 * _PHASE_CELL / _HYDRO_DT ** 2      # m/s^2 (1e-4 in lattice units)
_HYDRO_STEPS = 6000            # the lowest acoustic mode of the column decays as exp(-nu k^2 t) ~ 1e-4 by then
_HYDRO_TOLERANCE = 1e-2        # pressure (second order over the 4-cell interface) and spurious speed / sqrt(g h)
_WAVE_CELLS = (64, 32, 2)      # one wavelength along x (periodic), water 16 cells deep under 16 cells of air
_WAVE_DEPTH = 16.0             # cells (slip bottom at y = 0)
_WAVE_AMPLITUDE = 0.75         # cells (a k ~ 0.07: linear)
_WAVE_RATIO = 1e-3
_WAVE_TAU = 0.55               # low viscosity: viscous damping 2 nu k^2 ~ 0.3 per period
_WAVE_DT = _lattice_dt(_WAVE_TAU, cell=_PHASE_CELL)
_WAVE_G = 4.4e-4 * _PHASE_CELL / _WAVE_DT ** 2      # m/s^2 (4.4e-4 lattice: period ~1000 lattice steps)
_WAVE_STEPS = 5000
_WAVE_TOLERANCE = 3e-2         # the diffuse interface (W = 4 cells vs the 16-cell depth), weak nonlinearity, damping
_SESSILE_CELLS = (32, 24, 32)  # a quarter drop: symmetry (slip) faces x_lo and z_lo, the wall y_lo
_SESSILE_RADIUS = 16.0         # cells: the starting hemisphere (90 degrees)
_SESSILE_ANGLE = 60.0          # degrees through the drop
_SESSILE_RATIO = 0.1
_SESSILE_DT = _lattice_dt(1.0, cell=_PHASE_CELL)
_SESSILE_SIGMA = 0.01 * DENSITY * _PHASE_CELL ** 3 / _SESSILE_DT ** 2   # N/m (0.01 lattice)
_SESSILE_STEPS = 12000         # ~35 capillary times mu R / sigma
_SESSILE_TOLERANCE = 8e-2      # relative: ~5 degrees (diffuse contact line, stair-free flat wall)


def _two_phase_settings(ratio, **extra):
    return {'second_density': ratio * DENSITY, 'second_viscosity': ratio * DENSITY * _HEAVY_KINEMATIC, **extra}


def _phase_column(results):
    """(phase, pressure) column means over x and z and the y centres (float64)."""
    phase, (_, y, _) = volume(results, 'phase')
    pressure, _ = volume(results, 'pressure')
    return np.mean(phase, axis=(0, 2)), np.mean(pressure, axis=(0, 2)), y


def _hydrostatic_specs():
    level = repr(_HYDRO_LEVEL * _PHASE_CELL)
    return {RUN: phase_box_model(
        'Self-test: hydrostatic water column under air (3D phase field, density ratio)', _HYDRO_CELLS,
        [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
         FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
         FeatureSpec('water', 'initial_phase', ['all'],
                     {'phase': f'0.5 + 0.5 * tanh(2 * ({level} - y) / {_PHASE_WIDTH * _PHASE_CELL!r})'})],
        _two_phase_settings(_HYDRO_RATIO, surface_tension=0.0, phase_mobility=0.02, gravity_y=-_HYDRO_G),
        _HYDRO_STEPS, _HYDRO_DT)}


def hydrostatic_pressure(y, density):
    """p(y) - its mean of dp/dy = -rho(y) g (trapezoid over the given points, g along -y)."""
    pressure = np.concatenate(([0.0], np.cumsum(-0.5 * (density[1:] + density[:-1]) * np.diff(y)))) * _HYDRO_G
    return pressure - np.mean(pressure)


def _check_hydrostatic(results_by_name):
    """Column pressure against the hydrostatic quadrature of rho(phi) g of the measured phase (both relative to their
    means: a closed box fixes no level), scaled by rho1 g h; the spurious speed against sqrt(g h)."""
    results = results_by_name[RUN]
    phase, pressure, y = _phase_column(results)
    clipped = np.clip(phase, 0.0, 1.0)
    density = DENSITY * (clipped + (1.0 - clipped) * _HYDRO_RATIO)
    expected = hydrostatic_pressure(y, density)
    measured = pressure - np.mean(pressure)
    depth = _HYDRO_LEVEL * _PHASE_CELL
    scale = DENSITY * _HYDRO_G * depth
    speed, _ = volume(results, 'u_abs')
    errors = {'pressure': float(np.max(np.abs(measured - expected))) / scale,
              'speed': float(np.max(speed)) / math.sqrt(_HYDRO_G * depth)}
    return {'measured': float(measured[0] - measured[-1]), 'expected': float(expected[0] - expected[-1]),
            'error': max(errors.values()), 'tolerance': _HYDRO_TOLERANCE,
            'details': {'errors': errors, 'surface_y_m': float(np.interp(0.5, phase[::-1], y[::-1])),
                        'expected_surface_y_m': depth, 'water_head_Pa': scale}}


def two_layer_wave_frequency(gravity, wavenumber, depth, upper_depth, ratio):
    """Linear standing / travelling interface wave between two inviscid layers (rigid bottom and lid): omega^2 = g k
    (rho1 - rho2) / (rho1 coth(k h1) + rho2 coth(k h2)); ratio -> 0 gives the free-surface g k tanh(k h)."""
    k = wavenumber
    return math.sqrt(gravity * k * (1.0 - ratio)
                     / (1.0 / math.tanh(k * depth) + ratio / math.tanh(k * upper_depth)))


def damped_frequency_fit(times, values, omega_guess, decay, span=0.3, points=2401):
    """Angular frequency minimising the least-squares residual of values ~ c0 + c1 t + exp(-decay t) (a cos wt + b sin
    wt) (1 + c t) over w in omega_guess (1 +- span) (grid search, parabolic refinement): robust to acoustic noise."""
    times = times - times[0]
    envelope = np.exp(-decay * times)
    candidates = omega_guess * np.linspace(1.0 - span, 1.0 + span, points)
    residuals = np.empty(points)
    for index, omega in enumerate(candidates):
        wave = (np.cos(omega * times) * envelope, np.sin(omega * times) * envelope)
        basis = np.stack([np.ones_like(times), times, wave[0], wave[1], times * wave[0], times * wave[1]], axis=1)
        coefficients, *_ = np.linalg.lstsq(basis, values, rcond=None)
        residuals[index] = float(np.sum((basis @ coefficients - values) ** 2))
    best = int(np.argmin(residuals))
    if 0 < best < points - 1:
        left, middle, right = residuals[best - 1:best + 2]
        curvature = left - 2.0 * middle + right
        shift = 0.5 * (left - right) / curvature if curvature > 0.0 else 0.0
        return float(candidates[best] + shift * (candidates[1] - candidates[0]))
    return float(candidates[best])


def _wave_specs():
    length = _WAVE_CELLS[0] * _PHASE_CELL
    k = repr(2.0 * math.pi / length)
    surface = f'({_WAVE_DEPTH * _PHASE_CELL!r} + {_WAVE_AMPLITUDE * _PHASE_CELL!r} * cos({k} * x))'
    phase = f'0.5 + 0.5 * tanh(2 * ({surface} - y) / {_PHASE_WIDTH * _PHASE_CELL!r})'
    model = phase_box_model(
        'Self-test: standing gravity wave under air (3D phase field, density ratio)', _WAVE_CELLS,
        [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
         FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
         FeatureSpec('bottom', 'slip_wall', ['y_lo']),
         FeatureSpec('lid', 'slip_wall', ['y_hi']),
         FeatureSpec('water', 'initial_phase', ['all'], {'phase': phase}),
         FeatureSpec('hydrostatic', 'initial_velocity', ['all'],
                     {'u_x': 0.0, 'u_y': 0.0, 'u_z': 0.0,
                      'pressure': f'{DENSITY * _WAVE_G!r} * ({surface} - y) * ({phase})'}),
         FeatureSpec('probe', 'flow_probe', ['bottom_point'], {'component': 'pressure'})],
        _two_phase_settings(_WAVE_RATIO, surface_tension=0.0, phase_mobility=0.02, gravity_y=-_WAVE_G,
                            relaxation_time=_WAVE_TAU),
        _WAVE_STEPS, _WAVE_DT)
    point = GeometrySpec('bottom_point', 'point', {'x': 0.5 * _PHASE_CELL, 'y': 0.5 * _PHASE_CELL,
                                                   'z': 0.5 * _PHASE_CELL})
    return {RUN: dataclasses.replace(model, geometry=[point])}


def _wave_reference():
    k = 2.0 * math.pi / (_WAVE_CELLS[0] * _PHASE_CELL)
    depth = _WAVE_DEPTH * _PHASE_CELL
    upper = (_WAVE_CELLS[1] - _WAVE_DEPTH) * _PHASE_CELL
    return k, two_layer_wave_frequency(_WAVE_G, k, depth, upper, _WAVE_RATIO)


def _check_wave(results_by_name):
    """Angular frequency of the bottom pressure under the crest (damped-sinusoid fit) against the two-layer linear
    dispersion relation; phase conservation."""
    results = results_by_name[RUN]
    probe = results.result(FLUID, 'probe')
    times = np.asarray(probe['t'], dtype=np.float64)
    values = np.asarray(probe['values'], dtype=np.float64)
    k, expected = _wave_reference()
    decay = 2.0 * _HEAVY_KINEMATIC * k * k
    measured = damped_frequency_fit(times, values, expected, decay)
    phase, (x, y, _) = volume(results, 'phase')
    surface = _WAVE_DEPTH * _PHASE_CELL + _WAVE_AMPLITUDE * _PHASE_CELL * np.cos(k * x)
    start = float(np.sum(tanh_phase(surface[:, None] - y[None, :]))) * _WAVE_CELLS[2]
    errors = {'frequency': abs(measured - expected) / expected,
              'mass': abs(float(np.sum(phase)) - start) / start * _WAVE_TOLERANCE / _PHASE_MASS_TOLERANCE}
    depth = _WAVE_DEPTH * _PHASE_CELL
    return {'measured': measured, 'expected': expected, 'error': max(errors.values()), 'tolerance': _WAVE_TOLERANCE,
            'details': {'errors (mass scaled to the tolerance)': errors,
                        'free_surface_omega_rad_per_s': math.sqrt(_WAVE_G * k * math.tanh(k * depth)),
                        'shallow_water_omega_rad_per_s': k * math.sqrt(_WAVE_G * depth),
                        'samples': int(times.size)}}


def _sessile_specs():
    radius = repr(_SESSILE_RADIUS * _PHASE_CELL)
    drop = (f'0.5 + 0.5 * tanh(2 * ({radius} - sqrt(x**2 + y**2 + z**2)) / '
            f'{_PHASE_WIDTH * _PHASE_CELL!r})')
    return {RUN: phase_box_model(
        'Self-test: sessile drop contact angle (3D phase field, density ratio)', _SESSILE_CELLS,
        [FeatureSpec('symmetry', 'slip_wall', ['x_lo', 'z_lo', 'x_hi', 'z_hi', 'y_hi']),
         FeatureSpec('drop', 'initial_phase', ['all'], {'phase': drop})],
        _two_phase_settings(_SESSILE_RATIO, surface_tension=_SESSILE_SIGMA, phase_mobility=0.05,
                            contact_angle=_SESSILE_ANGLE),
        _SESSILE_STEPS, _SESSILE_DT)}


def spherical_cap_angle(volume_m3, height):
    """Contact angle [deg] through a spherical cap of volume V and height h on a plane: V = pi h^2 (3 R - h) / 3, cos
    theta = 1 - h / R."""
    radius = (3.0 * volume_m3 / (math.pi * height * height) + height) / 3.0
    return math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - height / radius))))


def _check_sessile(results_by_name):
    """Contact angle of the spherical cap with the drop's volume (4 sum(phi) dx^3 of the quarter) and height (phi = 1/2
    on the symmetry axis column, from the wall face y = 0) against contact_angle."""
    results = results_by_name[RUN]
    phase, (x, y, z) = volume(results, 'phase')
    full_volume = 4.0 * float(np.sum(phase)) * _PHASE_CELL ** 3
    axis_column = phase[0, :, 0]
    if not (axis_column[0] > 0.5 > axis_column[-1]):
        return {'measured': math.nan, 'expected': _SESSILE_ANGLE, 'error': math.inf, 'tolerance': _SESSILE_TOLERANCE,
                'details': {'axis_column': axis_column.tolist()}}
    height = float(np.interp(0.5, axis_column[::-1], y[::-1]))
    angle = spherical_cap_angle(full_volume, height)
    base = float(np.interp(0.5, phase[:, 0, 0][::-1], x[::-1]))
    start_volume = 2.0 / 3.0 * math.pi * (_SESSILE_RADIUS * _PHASE_CELL) ** 3
    speed, _ = volume(results, 'u_abs')
    return {'measured': angle, 'expected': _SESSILE_ANGLE, 'error': abs(angle - _SESSILE_ANGLE) / _SESSILE_ANGLE,
            'tolerance': _SESSILE_TOLERANCE,
            'details': {'height_m': height, 'volume_m3': full_volume, 'start_hemisphere_volume_m3': start_volume,
                        'base_radius_first_row_m': base,
                        'cap_base_radius_m': height / math.tan(math.radians(0.5 * angle)) if angle > 0 else math.nan,
                        'peak_spurious_speed_m_per_s': float(np.max(speed)),
                        'start_angle_deg': 90.0}}


# ---- k-epsilon RANS with wall functions: the log law in a turbulent channel ----
_KE_CELL = 1e-3                # m
_KE_HALF = 32                  # half-height h [cells]: walls on y at 0 and 2 h
_KE_BOX = (2 * _KE_CELL, 2 * _KE_HALF * _KE_CELL, 2 * _KE_CELL)
_KE_RE_TAU = 2000.0
_KE_UTAU_LATTICE = 0.003       # centreline ~0.07 lattice (Mach ~0.12)
_KE_NU_LATTICE = _KE_UTAU_LATTICE * _KE_HALF / _KE_RE_TAU            # 4.8e-5: molecular tau+ = 0.5 + 1.4e-4
_KE_DT = _KE_NU_LATTICE * _KE_CELL ** 2 * DENSITY / VISCOSITY        # s
_KE_UTAU = _KE_UTAU_LATTICE * _KE_CELL / _KE_DT                      # m/s
_KE_GRADIENT = DENSITY * _KE_UTAU ** 2 / (_KE_HALF * _KE_CELL)       # N/m^3: tau_w = G h
_KE_KAPPA = 0.41               # = solver3d.KARMAN_CONSTANT
_KE_B = 5.2                    # = rans3d.LOG_LAW_B
_KE_LOG_CELLS = 7              # y+ 31 .. 406 (y / h <= 0.2): the log layer
_KE_MAX_STEPS = 300000         # per march stage (mixing-length start, then k-epsilon)
_KE_TOLERANCE = 4e-2           # standard k-epsilon's implied kappa = sqrt(sigma_eps sqrt(C_mu) (C2 - C1)) = 0.433, not
                               # 0.41 (~2 % in u+ across the layer), plus the cell-centred wall treatment


def log_law_velocity(distance, friction_velocity, kinematic, kappa=_KE_KAPPA, b_constant=_KE_B):
    """u = u_tau (ln(y u_tau / nu) / kappa + B)."""
    return friction_velocity * (np.log(distance * friction_velocity / kinematic) / kappa + b_constant)


def _ke_specs():
    height = 2 * _KE_HALF * _KE_CELL
    kinematic = VISCOSITY / DENSITY
    distance = f'min(y, {height!r} - y)'
    start = (f'{_KE_UTAU!r} * (log({distance} * {_KE_UTAU / kinematic!r}) / {_KE_KAPPA!r} + {_KE_B!r})')
    return {RUN: box_model('Self-test: k-epsilon log law in a channel (3D flow, RANS)', _KE_BOX, [
        FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
        FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
        FeatureSpec('drive', 'body_force', ['all'], {'f_x': _KE_GRADIENT, 'f_y': 0.0, 'f_z': 0.0}),
        FeatureSpec('log_start', 'initial_velocity', ['all'], {'u_x': start, 'u_y': 0.0, 'u_z': 0.0, 'pressure': 0.0})],
        settings={'tolerance': 1e-5, 'relaxation_time': 0.5 + 3.0 * _KE_NU_LATTICE, 'max_steps': _KE_MAX_STEPS,
                  'turbulence_model': 'k_epsilon'}, cell=_KE_CELL)}


def _check_ke(results_by_name):
    """u+ = u / u_tau of the first _KE_LOG_CELLS cells from each wall (averaged over both halves) against the log law,
    u_tau = sqrt(G h / rho) exact from the force balance."""
    results = results_by_name[RUN]
    velocity_x, (_, y, _) = volume(results, 'u_x')
    profile = np.mean(velocity_x, axis=(0, 2))
    halves = 0.5 * (profile[:_KE_LOG_CELLS] + profile[::-1][:_KE_LOG_CELLS])
    distance = y[:_KE_LOG_CELLS]
    kinematic = VISCOSITY / DENSITY
    measured = halves / _KE_UTAU
    expected = log_law_velocity(distance, _KE_UTAU, kinematic) / _KE_UTAU
    errors = np.abs(measured - expected) / expected
    others = {component: float(np.max(np.abs(volume(results, component)[0]))) / _KE_UTAU
              for component in ('u_y', 'u_z')}
    error = max(float(np.max(errors)), *(value * _KE_TOLERANCE / 1e-2 for value in others.values()))
    return {'measured': float(measured[-1]), 'expected': float(expected[-1]), 'error': error,
            'tolerance': _KE_TOLERANCE,
            'details': {'u_plus': measured.tolist(), 'log_law_u_plus': expected.tolist(),
                        'y_plus': (distance * _KE_UTAU / kinematic).tolist(),
                        'centre_u_plus': float(profile[_KE_HALF] / _KE_UTAU),
                        'cross_flow_over_u_tau (scaled so that 1e-2 meets the tolerance)': others}}


# ---- porous media (Guo-Zhao): Brinkman channel, uniform Darcy-Forchheimer flow ----
_POROUS_DT = _lattice_dt(1.0)  # s (cells of _TURBULENT_CELL, tau 1: nu_lat = 1/6)
_KINEMATIC = VISCOSITY / DENSITY
_BRINKMAN_POROSITY = 0.5
_BRINKMAN_K = 8.0 * _TURBULENT_CELL ** 2                                    # m^2 (8 in lattice units)
_BRINKMAN_G = 2e-4 * DENSITY * _TURBULENT_CELL / _POROUS_DT ** 2            # N/m^3 (2e-4 lattice)
_BRINKMAN_TOLERANCE = 2e-2     # second order: boundary layers sqrt(K / eps) = 4 cells
_FORCHHEIMER_BOX = (4 * _TURBULENT_CELL,) * 3
_FORCHHEIMER_POROSITY = 0.6
_FORCHHEIMER_K = 2.0 * _TURBULENT_CELL ** 2                                 # m^2 (2 lattice)
_FORCHHEIMER_C = 5.0
_FORCHHEIMER_G = 1e-3 * DENSITY * _TURBULENT_CELL / _POROUS_DT ** 2         # N/m^3 (1e-3 lattice)
_FORCHHEIMER_TOLERANCE = 1e-4  # uniform flow: the implicit drag balance holds exactly (float32 noise)
_ANISOTROPIC_K = tuple(value * _TURBULENT_CELL ** 2 for value in (4.0, 0.5, 1.5))   # m^2 (4, 0.5, 1.5 lattice)
_ANISOTROPIC_C = 3.0
_ANISOTROPIC_G = tuple(value * DENSITY * _TURBULENT_CELL / _POROUS_DT ** 2 for value in (6e-4, 6e-4, -3e-4))
_ANISOTROPIC_TOLERANCE = 2e-4  # uniform flow: the Newton passes on |u| converge to float32 rounding


def brinkman_profile(y, height, acceleration, permeability, porosity, kinematic=_KINEMATIC):
    """Steady Brinkman channel (no-slip walls at 0 and height, mu_eff = mu): nu u'' - eps nu / K u + eps g = 0, u =
    g K / nu (1 - cosh(r (y - H/2)) / cosh(r H/2)), r = sqrt(eps / K)."""
    rate = math.sqrt(porosity / permeability)
    return (acceleration * permeability / kinematic
            * (1.0 - np.cosh(rate * (y - 0.5 * height)) / math.cosh(0.5 * rate * height)))


def darcy_forchheimer_speed(acceleration, permeability, forchheimer, kinematic=_KINEMATIC):
    """Uniform speed of nu / K u + c_F / sqrt(K) u^2 = g (the porosity cancels), the cancellation-free root."""
    a, b = kinematic / permeability, forchheimer / math.sqrt(permeability)
    return 2.0 * acceleration / (a + math.sqrt(a * a + 4.0 * b * acceleration))


def anisotropic_darcy_forchheimer_velocity(acceleration, permeabilities, forchheimer, kinematic=_KINEMATIC):
    """Uniform velocity of (nu / K_a + c_F / sqrt(K) |u|) u_a = g_a (diagonal K, K = (K_x K_y K_z)^(1/3) in the
    Forchheimer term; the porosity cancels): |u| by bisection of |u(s)| = s (float64)."""
    mean = (permeabilities[0] * permeabilities[1] * permeabilities[2]) ** (1.0 / 3.0)
    inertial = forchheimer / math.sqrt(mean)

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


def _porous_feature(permeability, porosity, forchheimer=0.0, axes=(0.0, 0.0, 0.0)):
    return FeatureSpec('bed', 'porous_medium', ['all'],
                       {'permeability': permeability, 'porosity': porosity, 'forchheimer': forchheimer,
                        'permeability_x': axes[0], 'permeability_y': axes[1], 'permeability_z': axes[2]})


def _brinkman_specs():
    return {RUN: box_model('Self-test: Brinkman channel (3D flow, porous medium)', _TURBULENT_BOX,
                           periodic_channel_features((_BRINKMAN_G, 0.0, 0.0))
                           + [_porous_feature(_BRINKMAN_K, _BRINKMAN_POROSITY)],
                           settings={'tolerance': 1e-6, 'relaxation_time': 1.0}, cell=_TURBULENT_CELL)}


def _check_brinkman(results_by_name):
    def expected(y):
        return brinkman_profile(y, _TURBULENT_HEIGHT, _BRINKMAN_G / DENSITY, _BRINKMAN_K, _BRINKMAN_POROSITY)
    peak = float(expected(np.array([0.5 * _TURBULENT_HEIGHT]))[0])
    errors, velocity_x = channel_errors(results_by_name[RUN], expected, peak)
    return {'measured': float(np.max(velocity_x)), 'expected': peak, 'error': max(errors.values()),
            'tolerance': _BRINKMAN_TOLERANCE,
            'details': {'errors': errors, 'darcy_speed_m_per_s': _BRINKMAN_G / DENSITY * _BRINKMAN_K / _KINEMATIC,
                        'open_channel_peak_m_per_s': _BRINKMAN_G * _TURBULENT_HEIGHT ** 2 / (8.0 * VISCOSITY)}}


def _forchheimer_specs():
    return {RUN: box_model('Self-test: uniform Darcy-Forchheimer flow (3D flow, porous medium)', _FORCHHEIMER_BOX, [
        FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
        FeatureSpec('periodic_y', 'periodic', ['y_lo', 'y_hi']),
        FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
        FeatureSpec('drive', 'body_force', ['all'], {'f_x': _FORCHHEIMER_G, 'f_y': 0.0, 'f_z': 0.0}),
        _porous_feature(_FORCHHEIMER_K, _FORCHHEIMER_POROSITY, _FORCHHEIMER_C)],
        settings={'tolerance': 1e-6, 'relaxation_time': 1.0}, cell=_TURBULENT_CELL)}


def _anisotropic_specs():
    return {RUN: box_model('Self-test: anisotropic Darcy-Forchheimer flow (3D flow, porous medium)', _FORCHHEIMER_BOX, [
        FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
        FeatureSpec('periodic_y', 'periodic', ['y_lo', 'y_hi']),
        FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']),
        FeatureSpec('drive', 'body_force', ['all'],
                    {'f_x': _ANISOTROPIC_G[0], 'f_y': _ANISOTROPIC_G[1], 'f_z': _ANISOTROPIC_G[2]}),
        _porous_feature(1.0, _FORCHHEIMER_POROSITY, _ANISOTROPIC_C, _ANISOTROPIC_K)],
        settings={'tolerance': 1e-6, 'relaxation_time': 1.0}, cell=_TURBULENT_CELL)}


def _check_anisotropic(results_by_name):
    """Every velocity component against the anisotropic Darcy-Forchheimer balance (relative to the speed)."""
    results = results_by_name[RUN]
    expected = anisotropic_darcy_forchheimer_velocity([g / DENSITY for g in _ANISOTROPIC_G], _ANISOTROPIC_K,
                                                      _ANISOTROPIC_C)
    speed = math.sqrt(sum(value * value for value in expected))
    errors, means = {}, {}
    for component, reference in zip(('u_x', 'u_y', 'u_z'), expected):
        values, _ = volume(results, component)
        errors[component] = float(np.max(np.abs(values - reference))) / speed
        means[component] = float(np.mean(values))
    isotropic = anisotropic_darcy_forchheimer_velocity([g / DENSITY for g in _ANISOTROPIC_G], (_ANISOTROPIC_K[0],) * 3,
                                                       _ANISOTROPIC_C)
    return {'measured': means['u_y'], 'expected': expected[1], 'error': max(errors.values()),
            'tolerance': _ANISOTROPIC_TOLERANCE,
            'details': {'errors': errors, 'means_m_per_s': means, 'expected_m_per_s': expected,
                        'isotropic_K_x_velocity_m_per_s': isotropic}}


def _check_forchheimer(results_by_name):
    results = results_by_name[RUN]
    expected = darcy_forchheimer_speed(_FORCHHEIMER_G / DENSITY, _FORCHHEIMER_K, _FORCHHEIMER_C)
    velocity_x, _ = volume(results, 'u_x')
    errors = {'u_x': float(np.max(np.abs(velocity_x - expected))) / expected}
    for component in ('u_y', 'u_z'):
        values, _ = volume(results, component)
        errors[component] = float(np.max(np.abs(values))) / expected
    return {'measured': float(np.mean(velocity_x)), 'expected': expected, 'error': max(errors.values()),
            'tolerance': _FORCHHEIMER_TOLERANCE,
            'details': {'errors': errors,
                        'darcy_speed_m_per_s': _FORCHHEIMER_G / DENSITY * _FORCHHEIMER_K / _KINEMATIC}}


_CHANNEL_TEXT = (f'uniform {CELL * 1e6:g} um cubic cells, a liquid of viscosity {VISCOSITY:g} Pa s and density '
                 f'{DENSITY:g} kg/m^3, steady tolerance {STEADY_SETTINGS["tolerance"]:g}, stationary study')

FLUID_3D_CASES = (
    SelfTestCase(
        name='fluid3d_poiseuille_force', label='3D flow: force-driven Poiseuille channel',
        description=(f'fluid_flow_3d in a {_FORCE_BOX[0] * 1e6:g} x {_FORCE_BOX[1] * 1e6:g} x {_FORCE_BOX[2] * 1e6:g} '
                     f'um box of {_CHANNEL_TEXT}: periodic x and z, no-slip walls on y, body_force G = '
                     f'{_CHANNEL_GRADIENT:g} N/m^3 along x. Exact at the cell centres (TRT magic 3/16, halfway '
                     'walls): u_x = G y (H - y) / (2 mu), u_y = u_z = 0. error = max deviation / peak; tolerance '
                     f'{_FORCE_TOLERANCE:g}.'),
        specs=_force_specs, check=_check_force),
    SelfTestCase(
        name='fluid3d_poiseuille_pressure', label='3D flow: pressure-driven Poiseuille channel',
        description=(f'fluid_flow_3d in a {_PRESSURE_BOX[0] * 1e6:g} x {_PRESSURE_BOX[1] * 1e6:g} x '
                     f'{_PRESSURE_BOX[2] * 1e6:g} um box of {_CHANNEL_TEXT}: pressure {_PRESSURE_DROP:g} Pa on x_lo, 0 '
                     'on x_hi (anti-bounce-back with the TRT shear term), walls on y, periodic z. Exact: the parabola '
                     'in every column, p = dp (1 - x / L) at the cell centres; measured = flow rate per m of depth '
                     f'against dp H^3 / (12 mu L). error = max(velocity / peak, pressure / dp); tolerance '
                     f'{_PRESSURE_TOLERANCE:g}.'),
        specs=_pressure_specs, check=_check_pressure),
    SelfTestCase(
        name='fluid3d_couette_z', label='3D flow: wall sliding along z',
        description=(f'fluid_flow_3d in a {_COUETTE_BOX[0] * 1e6:g} x {_COUETTE_BOX[1] * 1e6:g} x '
                     f'{_COUETTE_BOX[2] * 1e6:g} um box of {_CHANNEL_TEXT}: periodic x and z, y_lo fixed, y_hi '
                     f'sliding at velocity_z = {PEAK_VELOCITY:g} m/s. Exact: u_z = U y / H, u_x = u_y = 0 (the z '
                     f'component of the wall face values). Tolerance {_COUETTE_TOLERANCE:g}.'),
        specs=_couette_specs, check=_check_couette),
    SelfTestCase(
        name='fluid3d_duct_force', label='3D flow: rectangular duct',
        description=(f'fluid_flow_3d in a {_DUCT_BOX[0] * 1e6:g} um long periodic duct of {_DUCT_BOX[1] * 1e6:g} x '
                     f'{_DUCT_BOX[2] * 1e6:g} um cross-section ({_CHANNEL_TEXT}), walls on the four y / z faces (the '
                     'edge links of two walls), body force for a centre speed of '
                     f'{PEAK_VELOCITY:g} m/s. Exact: the Fourier series of the rectangular duct. error = max '
                     f'deviation / centre speed; tolerance {_DUCT_TOLERANCE:g} (second-order corners).'),
        specs=_duct_specs, check=_check_duct),
    SelfTestCase(
        name='fluid3d_plug_slip', label='3D flow: plug flow between slip faces',
        description=(f'fluid_flow_3d in a {_PLUG_BOX[0] * 1e6:g} x {_PLUG_BOX[1] * 1e6:g} x {_PLUG_BOX[2] * 1e6:g} um '
                     f'box of {_CHANNEL_TEXT}: slip faces on y and z, inlet_velocity {PEAK_VELOCITY:g} m/s on x_lo, '
                     'pressure 0 on x_hi, started at that flow (initial_velocity). Uniform flow at zero pressure is a '
                     'fixed point of correct face rules (slip mirror, velocity and pressure faces and the edge links '
                     'between them), so the steady march stops at once; error = max(|u - U| / U, |p| / (rho U^2)); '
                     f'tolerance {_PLUG_TOLERANCE:g}.'),
        specs=_plug_specs, check=_check_plug),
    SelfTestCase(
        name='fluid3d_smagorinsky_channel', label='3D flow: Smagorinsky eddy viscosity in a channel',
        description=(f"fluid_flow_3d with turbulence_model 'les_smagorinsky' (C_s = {_SMAGORINSKY_CONSTANT:g}) in a "
                     f'{_TURBULENT_TEXT}. A steady laminar channel tests the closure only (no eddies are resolved): '
                     'the eddy viscosity (C_s dx)^2 |S| from the local non-equilibrium stress and the per-cell '
                     f'relaxation it sets. {_TURBULENT_REFERENCE}'),
        specs=_turbulent_specs('Self-test: Smagorinsky channel (3D flow)',
                               {'turbulence_model': 'les_smagorinsky', 'smagorinsky_constant': _SMAGORINSKY_CONSTANT}),
        check=_turbulent_check(_smagorinsky_length)),
    SelfTestCase(
        name='fluid3d_mixing_length_channel', label='3D flow: mixing-length (RANS) channel',
        description=(f"fluid_flow_3d with turbulence_model 'mixing_length' (l = {_KARMAN:g} d, no cap) in a "
                     f'{_TURBULENT_TEXT}. Tests the wall distance d of the cell centres (halfway walls: d = 0.5 dx in '
                     'the first cell; periodic axes wrapped) and the eddy viscosity l^2 |S|. '
                     f'{_TURBULENT_REFERENCE}'),
        specs=_turbulent_specs('Self-test: mixing-length channel (3D flow)', {'turbulence_model': 'mixing_length'}),
        check=_turbulent_check(_mixing_length)),
    SelfTestCase(
        name='fluid3d_k_epsilon_log_law', label='3D flow: k-epsilon log law in a turbulent channel (RANS)',
        description=(f"fluid_flow_3d with turbulence_model 'k_epsilon' (standard constants, equilibrium wall functions "
                     f'on the wall faces) in a {_KE_BOX[0] * 1e3:g} x {_KE_BOX[1] * 1e3:g} x {_KE_BOX[2] * 1e3:g} mm '
                     f'channel of {_KE_CELL * 1e3:g} mm cells (periodic x and z, walls on y, half-height {_KE_HALF} '
                     f'cells), Re_tau = u_tau h / nu = {_KE_RE_TAU:g} (relaxation_time 0.5 + {3 * _KE_NU_LATTICE:.3g}: '
                     f'the molecular viscosity alone is below the lattice limit), body force G = {_KE_GRADIENT:.4g} '
                     f'N/m^3, started from the log-law profile, stationary march (a mixing-length stage, then '
                     f'k-epsilon; max_steps {_KE_MAX_STEPS} per stage). Reference: u_tau = sqrt(G h / rho) (exact '
                     f'force balance) and the log law u+ = ln(y+) / {_KE_KAPPA:g} + {_KE_B:g} over the first '
                     f'{_KE_LOG_CELLS} cells from each wall (y+ 31 .. 406, y / h <= 0.2; the first cell is set by the '
                     'wall function, the others test the transported k and eps). error = max |u+ / u+_log - 1| (and '
                     f'the cross flow); tolerance {_KE_TOLERANCE:g} (standard k-epsilon implies kappa ~0.43). Not in '
                     'the cpu-vs-gpu parity set (two long marches).'),
        specs=_ke_specs, check=_check_ke),
    SelfTestCase(
        name='fluid3d_power_law_channel', label='3D flow: power-law fluid in a channel',
        description=(f"fluid_flow_3d with viscosity_model 'power_law' (n = {_POWER_INDEX:g}, K = {_POWER_K:.4g} Pa s^n, "
                     f'capped at the material viscosity: the centre of the channel; relaxation_time {_POWER_TAU:g}) '
                     f'in a {_GNF_TEXT}, G = {_POWER_G:.4g} N/m^3. {_GNF_REFERENCE} Tolerance {_GNF_TOLERANCE:g}.'),
        specs=_gnf_specs('Self-test: power-law channel (3D flow)', _POWER_G,
                         {'relaxation_time': _POWER_TAU, 'max_steps': _GNF_MAX_STEPS, 'viscosity_model': 'power_law',
                          'consistency_index': _POWER_K, 'flow_index': _POWER_INDEX}),
        check=_gnf_check(_POWER_G, _power_viscosity, _GNF_TOLERANCE)),
    SelfTestCase(
        name='fluid3d_carreau_channel', label='3D flow: Carreau fluid in a channel',
        description=(f"fluid_flow_3d with viscosity_model 'carreau' (mu0 = the material viscosity, mu_inf = "
                     f'{_CARREAU_MU_INF:.4g} Pa s, lambda = {_CARREAU_TIME:.4g} s, n = {_CARREAU_INDEX:g}; '
                     f'relaxation_time {_CARREAU_TAU:g}) in a {_GNF_TEXT}, G = {_CARREAU_G:.4g} N/m^3. '
                     f'{_GNF_REFERENCE} Tolerance {_GNF_TOLERANCE:g}.'),
        specs=_gnf_specs('Self-test: Carreau channel (3D flow)', _CARREAU_G,
                         {'relaxation_time': _CARREAU_TAU, 'max_steps': _GNF_MAX_STEPS, 'viscosity_model': 'carreau',
                          'carreau_time': _CARREAU_TIME, 'viscosity_infinity': _CARREAU_MU_INF,
                          'flow_index': _CARREAU_INDEX}),
        check=_gnf_check(_CARREAU_G, _carreau_viscosity, _GNF_TOLERANCE)),
    SelfTestCase(
        name='fluid3d_bingham_channel', label='3D flow: Bingham (Papanastasiou) fluid in a channel',
        description=(f"fluid_flow_3d with viscosity_model 'bingham' (mu_p = the material viscosity, tau_y = "
                     f'{_BINGHAM_YIELD:.4g} Pa, m = {_BINGHAM_M:.4g} s; relaxation_time {_BINGHAM_TAU:g}) in a '
                     f'{_GNF_TEXT}, G = {_BINGHAM_G:.4g} N/m^3 (wall stress 2.4 tau_y: a plug over the middle ~40 % '
                     f'of the channel). {_GNF_REFERENCE} Tolerance {_BINGHAM_TOLERANCE:g} (the regularised yield '
                     'transition over a few cells).'),
        specs=_gnf_specs('Self-test: Bingham channel (3D flow)', _BINGHAM_G,
                         {'relaxation_time': _BINGHAM_TAU, 'max_steps': _GNF_MAX_STEPS, 'viscosity_model': 'bingham',
                          'yield_stress': _BINGHAM_YIELD, 'regularisation_time': _BINGHAM_M}),
        check=_gnf_check(_BINGHAM_G, _bingham_viscosity, _BINGHAM_TOLERANCE)),
    SelfTestCase(
        name='fluid3d_laplace_drop', label='3D flow: Laplace pressure of a drop (phase field)',
        description=(f"fluid_flow_3d with multiphase 'phase_field' in a periodic cube of {_LAPLACE_CELLS}^3 cells of "
                     f'{_PHASE_CELL * 1e3:g} mm (both fluids: viscosity {VISCOSITY:g} Pa s, density {DENSITY:g} '
                     f'kg/m^3), a drop of radius {_LAPLACE_RADIUS:g} cells started on the tanh profile (W = '
                     f'{_PHASE_WIDTH:g} cells), surface tension {_LAPLACE_SIGMA:.4g} N/m (0.01 in lattice units), '
                     f'{_LAPLACE_STEPS} transient lattice steps. Exact (Young-Laplace, 3D): p_in - p_out = 2 sigma / '
                     'R; measured = mean pressure where phi > 0.99 minus where phi < 0.01, R from the phase volume '
                     '(3 sum(phi) dx^3 / 4 pi)^(1/3). error = max(|jump / (2 sigma / R) - 1|, the relative change of '
                     f'sum(phi) scaled so that {_PHASE_MASS_TOLERANCE:g} meets the tolerance); tolerance '
                     f'{_LAPLACE_TOLERANCE:g}. The spurious-current peak is in the details.'),
        specs=_laplace_specs, check=_check_laplace),
    SelfTestCase(
        name='fluid3d_two_layer_couette', label='3D flow: two-layer Couette flow (phase field, viscosity contrast)',
        description=(f"fluid_flow_3d with multiphase 'phase_field' in a {_LAYER_CELLS[0]} x {_LAYER_CELLS[1]} x "
                     f'{_LAYER_CELLS[2]} box of {_PHASE_CELL * 1e3:g} mm cells: the material ({VISCOSITY:g} Pa s) '
                     f'below y = H/2, the second fluid ({_LAYER_RATIO:g} x as viscous, same density) above, a flat '
                     f'tanh interface (W = {_PHASE_WIDTH:g} cells, no surface tension), periodic x and z, y_lo fixed, '
                     f'y_hi sliding at {_LAYER_VELOCITY:.4g} m/s along x, {_LAYER_STEPS} transient lattice steps from '
                     'rest. Exact: uniform shear stress, u(y) = U int_0^y dy / mu / int_0^H dy / mu with mu(y) of the '
                     'tanh profile (quadrature); a single fluid would give the linear profile (mean in the details). '
                     'error = max(|u_x - u_ref| / U, |u_y|, |u_z| / U, the scaled relative change of sum(phi)); '
                     f'tolerance {_LAYER_TOLERANCE:g}.'),
        specs=_layer_specs, check=_check_layer),
    SelfTestCase(
        name='fluid3d_hydrostatic_column', label='3D flow: hydrostatic water column under air (phase field)',
        description=(f"fluid_flow_3d with multiphase 'phase_field' in a {_HYDRO_CELLS[0]} x {_HYDRO_CELLS[1]} x "
                     f'{_HYDRO_CELLS[2]} box of {_PHASE_CELL * 1e3:g} mm cells (periodic x and z, walls on y): water '
                     f'({DENSITY:g} kg/m^3) below y = {_HYDRO_LEVEL:g} cells, a second fluid of density ratio '
                     f'{_HYDRO_RATIO:g} above (same kinematic viscosity), gravity {_HYDRO_G:.4g} m/s^2 along -y (1e-4 '
                     f'in lattice units), no surface tension, {_HYDRO_STEPS} lattice steps from zero pressure. Exact: '
                     'dp/dy = -rho(phi) g with rho = phi rho1 + (1 - phi) rho2 of the measured column phase '
                     '(trapezoid quadrature), both profiles relative to their means (a closed box fixes no level). '
                     'Tests the velocity-based density-ratio forcing (rho g - p* c_s^2 grad rho) and the published '
                     'pressure p* c_s^2 rho(phi). error = max(|p - p_ref| / (rho1 g h), max |u| / sqrt(g h)); '
                     f'tolerance {_HYDRO_TOLERANCE:g}.'),
        specs=_hydrostatic_specs, check=_check_hydrostatic),
    SelfTestCase(
        name='fluid3d_standing_wave', label='3D flow: standing gravity wave under air (phase field, dispersion)',
        description=(f"fluid_flow_3d with multiphase 'phase_field' in a {_WAVE_CELLS[0]} x {_WAVE_CELLS[1]} x "
                     f'{_WAVE_CELLS[2]} tank of {_PHASE_CELL * 1e3:g} mm cells: periodic x (one wavelength) and z, '
                     f'slip bottom and lid, water {_WAVE_DEPTH:g} cells deep under air (density ratio '
                     f'{_WAVE_RATIO:g}, same kinematic viscosity, relaxation_time {_WAVE_TAU:g}), gravity '
                     f'{_WAVE_G:.4g} m/s^2 along -y, no surface tension; the surface starts at rest as h + a cos(k x) '
                     f'(a = {_WAVE_AMPLITUDE:g} cells) with its hydrostatic pressure; {_WAVE_STEPS} lattice steps '
                     '(~5 periods). Exact (linear, inviscid): omega^2 = g k (rho1 - rho2) / (rho1 coth(k h1) + rho2 '
                     'coth(k h2)) (= g k tanh(k h) for rho2 -> 0). measured = the angular frequency of the bottom '
                     'pressure under the crest (least-squares damped sinusoid, decay 2 nu k^2 with a linear '
                     'correction). error = max(|omega / omega_ref - 1|, the scaled relative change of sum(phi)); '
                     f'tolerance {_WAVE_TOLERANCE:g}.'),
        specs=_wave_specs, check=_check_wave),
    SelfTestCase(
        name='fluid3d_sessile_drop', label='3D flow: sessile drop contact angle (phase field)',
        description=(f"fluid_flow_3d with multiphase 'phase_field': a quarter drop (symmetry slip faces x_lo and z_lo) "
                     f'on the wall y_lo in a {_SESSILE_CELLS[0]} x {_SESSILE_CELLS[1]} x {_SESSILE_CELLS[2]} box of '
                     f'{_PHASE_CELL * 1e3:g} mm cells (slip elsewhere), started as a hemisphere of radius '
                     f'{_SESSILE_RADIUS:g} cells (90 degrees), contact_angle {_SESSILE_ANGLE:g} degrees, surface '
                     f'tension {_SESSILE_SIGMA:.4g} N/m (0.01 lattice), density ratio {_SESSILE_RATIO:g}, no gravity, '
                     f'{_SESSILE_STEPS} lattice steps. Exact: a spherical cap of the same volume, theta from its '
                     'height h and volume V (V = pi h^2 (3 R - h) / 3, cos theta = 1 - h / R); measured = that angle '
                     'with V = 4 sum(phi) dx^3 and h the phi = 1/2 point of the column on the symmetry axis. error = '
                     f'|theta / theta_ref - 1|; tolerance {_SESSILE_TOLERANCE:g} (~5 degrees).'),
        specs=_sessile_specs, check=_check_sessile),
    SelfTestCase(
        name='fluid3d_brinkman_channel', label='3D flow: Brinkman channel (porous medium)',
        description=(f'fluid_flow_3d with a porous_medium on the whole channel (K = {_BRINKMAN_K:.4g} m^2 = 8 dx^2, '
                     f'porosity {_BRINKMAN_POROSITY:g}, no Forchheimer term) in a {_GNF_TEXT.split(" (max_steps")[0]}, '
                     f'relaxation_time 1, G = {_BRINKMAN_G:.4g} N/m^3 (2e-4 in lattice units). Exact (Guo-Zhao, mu_eff '
                     "= mu): nu u'' - eps nu / K u + eps g = 0, u = g K / nu (1 - cosh(r (y - H/2)) / cosh(r H/2)), "
                     'r = sqrt(eps / K): Darcy flow in the core, Brinkman layers of sqrt(K / eps) = 4 cells at the '
                     'walls. error = max(|u - u_ref| / u_ref(centre),'
                     f' |u_y|, |u_z| / u_ref(centre)); tolerance {_BRINKMAN_TOLERANCE:g}.'),
        specs=_brinkman_specs, check=_check_brinkman),
    SelfTestCase(
        name='fluid3d_darcy_forchheimer', label='3D flow: uniform Darcy-Forchheimer flow (porous medium)',
        description=(f'fluid_flow_3d in a fully periodic {_FORCHHEIMER_BOX[0] * 1e3:g} mm cube of '
                     f'{_TURBULENT_CELL * 1e3:g} mm cells filled with a porous_medium (K = {_FORCHHEIMER_K:.4g} m^2, '
                     f'porosity {_FORCHHEIMER_POROSITY:g}, Forchheimer c_F = {_FORCHHEIMER_C:g}), body force G = '
                     f'{_FORCHHEIMER_G:.4g} N/m^3 along x, stationary march. Exact: mu / K u + rho c_F / sqrt(K) u^2 = '
                     'G (uniform flow; the porosity cancels), u = 2 g / (a + sqrt(a^2 + 4 b g)), a = nu / K, b = c_F / '
                     'sqrt(K): tests the implicit Forchheimer velocity of the step. error = max(|u_x - u| / u, |u_y|, '
                     f'|u_z| / u); tolerance {_FORCHHEIMER_TOLERANCE:g}. The Darcy speed g K / nu (details) shows the '
                     'Forchheimer term matters.'),
        specs=_forchheimer_specs, check=_check_forchheimer),
    SelfTestCase(
        name='fluid3d_anisotropic_porous', label='3D flow: anisotropic Darcy-Forchheimer flow (porous medium)',
        description=(f'fluid_flow_3d in a fully periodic {_FORCHHEIMER_BOX[0] * 1e3:g} mm cube of '
                     f'{_TURBULENT_CELL * 1e3:g} mm cells filled with a porous_medium of diagonal permeability '
                     f'(K_x, K_y, K_z) = (4, 0.5, 1.5) dx^2, porosity {_FORCHHEIMER_POROSITY:g}, Forchheimer c_F = '
                     f'{_ANISOTROPIC_C:g}, body force ({_ANISOTROPIC_G[0]:.4g}, {_ANISOTROPIC_G[1]:.4g}, '
                     f'{_ANISOTROPIC_G[2]:.4g}) N/m^3, stationary march. Exact: (nu / K_a + c_F / sqrt(K) |u|) u_a = '
                     'g_a with K = (K_x K_y K_z)^(1/3) (uniform flow; the porosity cancels; |u| by bisection): the '
                     'flow turns away from the force towards the more permeable axis. Tests the per-axis drag and '
                     'the Newton passes of the implicit velocity. error = max |u_a - u_a,ref| / |u_ref|; tolerance '
                     f'{_ANISOTROPIC_TOLERANCE:g}. The isotropic (K_x everywhere) velocity is in the details.'),
        specs=_anisotropic_specs, check=_check_anisotropic),
)


def fluid3d_parity_case(name, label, wrapped_cases, max_wall_time):
    """backend_parity_case of fluid_flow_3d cases (the numpy twins of the D3Q19 kernels on the cpu)."""
    case = backend_parity_case(name, label, wrapped_cases, max_wall_time=max_wall_time)
    names = ', '.join(wrapped.name for wrapped in wrapped_cases)
    return dataclasses.replace(case, description=(
        f'The fluid_flow_3d cases {names} on solver_defaults.backend cpu (numpy twins of the D3Q19 step with its face '
        'rules, the lattice -> SI and check kernels) and gpu: each case\'s check grades the cpu runs and its measured '
        f'value must match the gpu run within a relative {PARITY_TOLERANCE:g}. Without a usable GPU only the cpu '
        'checks count.'))


SELFTEST_CASES_3D = FLUID_3D_CASES + (
    fluid3d_parity_case('fluid3d_cpu_gpu', '3D flow: CPU backend vs GPU',
                        tuple(case for case in FLUID_3D_CASES
                              if case.name in ('fluid3d_poiseuille_force', 'fluid3d_poiseuille_pressure',
                                               'fluid3d_plug_slip', 'fluid3d_smagorinsky_channel',
                                               'fluid3d_bingham_channel', 'fluid3d_two_layer_couette',
                                               'fluid3d_hydrostatic_column', 'fluid3d_brinkman_channel',
                                               'fluid3d_anisotropic_porous')),
                        max_wall_time=1800.0),
)
