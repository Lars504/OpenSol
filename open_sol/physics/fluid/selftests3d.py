"""Analytic self-tests of fluid_flow_3d (D3Q19 lattice Boltzmann): force- and pressure-driven Poiseuille channels, a
sliding wall along z (Couette), the rectangular duct (Fourier series), plug flow between slip faces from a velocity
inlet to a pressure outlet, the turbulence closures (Smagorinsky, mixing length) in a channel against a quadrature of
the stress balance, and their cpu-vs-gpu parity; registered by definition3d.register."""
import dataclasses
import math

import numpy as np

from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.spec import DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec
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
                                               'fluid3d_plug_slip', 'fluid3d_smagorinsky_channel')),
                        max_wall_time=1800.0),
)
