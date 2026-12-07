"""Analytic self-tests of compressible_flow (finite-volume ideal gas): the Sod shock tube against the exact Riemann
solution, discrete mass / momentum / energy conservation in a periodic box, the viscous decay of a shear wave, and the
cpu-vs-gpu parity of the shock tube; registered by definition_compressible.register."""
import dataclasses
import math

import numpy as np

from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from ..em.selftests_backend import PARITY_TOLERANCE, backend_parity_case

COMPRESSIBLE_TYPE_NAME = 'compressible_flow'   # = definition_compressible.COMPRESSIBLE_TYPE_NAME
GAS = 'gas'
RUN = 'run'
GAMMA = 1.4


# ---- exact Riemann solution (Toro, chapter 4) ----
def _pressure_function(pressure, density, sound, state_pressure, gamma):
    """f_K(p) of the left / right state and its shock (p > p_K) or rarefaction branch."""
    if pressure > state_pressure:
        a = 2.0 / ((gamma + 1.0) * density)
        b = (gamma - 1.0) / (gamma + 1.0) * state_pressure
        return (pressure - state_pressure) * math.sqrt(a / (pressure + b))
    return 2.0 * sound / (gamma - 1.0) * ((pressure / state_pressure) ** ((gamma - 1.0) / (2.0 * gamma)) - 1.0)


def riemann_star(left, right, gamma=GAMMA):
    """(p*, u*) of the Riemann problem of the primitive states (rho, u, p) (bisection on f_L + f_R + du = 0)."""
    (rho_l, u_l, p_l), (rho_r, u_r, p_r) = left, right
    c_l, c_r = math.sqrt(gamma * p_l / rho_l), math.sqrt(gamma * p_r / rho_r)

    def mismatch(pressure):
        return (_pressure_function(pressure, rho_l, c_l, p_l, gamma)
                + _pressure_function(pressure, rho_r, c_r, p_r, gamma) + u_r - u_l)
    low, high = 1e-12 * min(p_l, p_r), 10.0 * max(p_l, p_r)
    while mismatch(high) < 0.0:
        high *= 10.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if mismatch(middle) < 0.0:
            low = middle
        else:
            high = middle
    pressure = 0.5 * (low + high)
    velocity = 0.5 * (u_l + u_r) + 0.5 * (_pressure_function(pressure, rho_r, c_r, p_r, gamma)
                                          - _pressure_function(pressure, rho_l, c_l, p_l, gamma))
    return pressure, velocity


def riemann_sample(speed, left, right, gamma=GAMMA):
    """Exact primitive state (rho, u, p) at x / t = speed of the Riemann problem (left, right)."""
    p_star, u_star = riemann_star(left, right, gamma)
    g6 = (gamma - 1.0) / (gamma + 1.0)
    exponent = (gamma - 1.0) / (2.0 * gamma)
    if speed <= u_star:
        rho, u, p = left
        c = math.sqrt(gamma * p / rho)
        if p_star > p:
            shock = u - c * math.sqrt((gamma + 1.0) / (2.0 * gamma) * p_star / p + exponent)
            if speed <= shock:
                return left
            return rho * (p_star / p + g6) / (g6 * p_star / p + 1.0), u_star, p_star
        head, tail = u - c, u_star - c * (p_star / p) ** exponent
        if speed <= head:
            return left
        if speed >= tail:
            return rho * (p_star / p) ** (1.0 / gamma), u_star, p_star
        fan_u = 2.0 / (gamma + 1.0) * (c + 0.5 * (gamma - 1.0) * u + speed)
        fan_c = 2.0 / (gamma + 1.0) * (c + 0.5 * (gamma - 1.0) * (u - speed))
        return (rho * (fan_c / c) ** (2.0 / (gamma - 1.0)), fan_u,
                p * (fan_c / c) ** (2.0 * gamma / (gamma - 1.0)))
    rho, u, p = right
    c = math.sqrt(gamma * p / rho)
    if p_star > p:
        shock = u + c * math.sqrt((gamma + 1.0) / (2.0 * gamma) * p_star / p + exponent)
        if speed >= shock:
            return right
        return rho * (p_star / p + g6) / (g6 * p_star / p + 1.0), u_star, p_star
    head, tail = u + c, u_star + c * (p_star / p) ** exponent
    if speed >= head:
        return right
    if speed <= tail:
        return rho * (p_star / p) ** (1.0 / gamma), u_star, p_star
    fan_u = 2.0 / (gamma + 1.0) * (-c + 0.5 * (gamma - 1.0) * u + speed)
    fan_c = 2.0 / (gamma + 1.0) * (c - 0.5 * (gamma - 1.0) * (u - speed))
    return (rho * (fan_c / c) ** (2.0 / (gamma - 1.0)), fan_u, p * (fan_c / c) ** (2.0 * gamma / (gamma - 1.0)))


def gas(selection=('all',), **extra):
    return MaterialSpec('gas', properties={'heat_capacity_ratio': GAMMA, 'gas_constant': 287.0, **extra},
                        selection=list(selection))


def gas_model(title, size, cell, features, duration, materials=None, settings=None, probe=None):
    """Time-dependent compressible_flow model of a 2D box (size_x, size_y) of uniform square cells with a pressure
    gas_probe at `probe` (x, y; default the first cell)."""
    probe = probe or (0.5 * cell, 0.5 * cell)
    return ModelSpec(
        title=title,
        domain=DomainSpec(size_x=size[0], size_y=size[1]),
        geometry=[GeometrySpec('probe_point', 'point', {'x': probe[0], 'y': probe[1]})],
        materials=list(materials or [gas()]),
        physics=[PhysicsSpec(GAS, COMPRESSIBLE_TYPE_NAME, settings=dict(settings or {}), features=[
            *features, FeatureSpec('probe', 'gas_probe', ['probe_point'], {'component': 'pressure'})])],
        mesh=MeshSpec(mode='uniform', dx=cell),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}))


def field_values(results, component):
    """(float64 window values (nx, ny), x centres) of a gas field."""
    data = results.field(f'{GAS}.{component}')
    return np.asarray(data.values, dtype=np.float64), np.asarray(data.x_centers, dtype=np.float64)


def final_time(results):
    """Time of the last step (the probe's last sample)."""
    return float(np.asarray(results.result(GAS, 'probe')['t'], dtype=np.float64)[-1])


# ---- Sod shock tube ----
_SOD_CELLS = 200
_SOD_LENGTH = 1.0                      # m
_SOD_CELL = _SOD_LENGTH / _SOD_CELLS
_SOD_LEFT = (1.0, 0.0, 1.0)            # rho [kg/m^3], u [m/s], p [Pa]
_SOD_RIGHT = (0.125, 0.0, 0.1)
_SOD_DURATION = 0.2                    # s: shock at x ~ 0.85, rarefaction head at ~0.26 (walls untouched)
_SOD_TOLERANCE = 2.5e-2                # L1 error / mean: MUSCL-minmod at 200 cells smears the contact and shock


def _sod_specs():
    left, right = _SOD_LEFT, _SOD_RIGHT
    return {RUN: gas_model(
        'Self-test: Sod shock tube (compressible flow)', (_SOD_LENGTH, _SOD_CELL), _SOD_CELL, [
            FeatureSpec('start', 'initial_state', ['all'], {
                'density': f'where(x < {0.5 * _SOD_LENGTH!r}, {left[0]!r}, {right[0]!r})',
                'velocity_x': 0.0, 'velocity_y': 0.0, 'velocity_z': 0.0,
                'pressure': f'where(x < {0.5 * _SOD_LENGTH!r}, {left[2]!r}, {right[2]!r})'}),
            FeatureSpec('sides', 'slip_wall', ['y_lo', 'y_hi'])],
        _SOD_DURATION)}


def _check_sod(results_by_name):
    results = results_by_name[RUN]
    time = final_time(results)
    density, x = field_values(results, 'density')
    velocity, _ = field_values(results, 'u_x')
    pressure, _ = field_values(results, 'pressure')
    exact = np.array([riemann_sample((position - 0.5 * _SOD_LENGTH) / time, _SOD_LEFT, _SOD_RIGHT) for position in x])
    errors = {}
    for name, values, column, scale in (('density', density, 0, np.mean(exact[:, 0])),
                                        ('pressure', pressure, 2, np.mean(exact[:, 2])),
                                        ('u_x', velocity, 1, float(np.max(np.abs(exact[:, 1]))))):
        errors[name] = float(np.mean(np.abs(values[:, 0] - exact[:, column]))) / scale
    p_star, u_star = riemann_star(_SOD_LEFT, _SOD_RIGHT)
    plateau = (x > 0.5 * _SOD_LENGTH + 0.4 * u_star * time) & (x < 0.5 * _SOD_LENGTH + 0.8 * u_star * time)
    measured = float(np.mean(pressure[plateau, 0])) if plateau.any() else math.nan
    return {'measured': measured, 'expected': p_star, 'error': max(errors.values()), 'tolerance': _SOD_TOLERANCE,
            'details': {'errors': errors, 'final_time_s': time, 'u_star': u_star}}


# ---- conservation in a periodic box ----
_BOX_CELLS = (32, 24)
_BOX_CELL = 1.0 / 32
_BOX_DURATION = 0.3
_CONSERVATION_TOLERANCE = 1e-5         # float32 sums of the fluxes: rounding only
_BOX_DENSITY = '1.0 + 0.2 * sin(2 * pi * x) * cos(2 * pi * y / 0.75)'
_BOX_U = '0.3 * cos(2 * pi * y / 0.75)'
_BOX_V = '0.2 * sin(2 * pi * x)'
_BOX_PRESSURE = '1.0 + 0.3 * cos(2 * pi * (x + y / 0.75))'


def _box_specs():
    size = (_BOX_CELLS[0] * _BOX_CELL, _BOX_CELLS[1] * _BOX_CELL)
    return {RUN: gas_model(
        'Self-test: conservation in a periodic box (compressible flow)', size, _BOX_CELL, [
            FeatureSpec('start', 'initial_state', ['all'], {
                'density': _BOX_DENSITY, 'velocity_x': _BOX_U, 'velocity_y': _BOX_V, 'velocity_z': 0.0,
                'pressure': _BOX_PRESSURE}),
            FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
            FeatureSpec('periodic_y', 'periodic', ['y_lo', 'y_hi'])],
        _BOX_DURATION)}


def _box_initial_totals():
    """(mass, x momentum, y momentum, energy) sums of the initial state at the cell centres (per m of depth)."""
    x = (np.arange(_BOX_CELLS[0]) + 0.5) * _BOX_CELL
    y = (np.arange(_BOX_CELLS[1]) + 0.5) * _BOX_CELL
    x, y = np.meshgrid(x, y, indexing='ij')
    density = 1.0 + 0.2 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y / 0.75)
    u = 0.3 * np.cos(2 * np.pi * y / 0.75)
    v = 0.2 * np.sin(2 * np.pi * x)
    pressure = 1.0 + 0.3 * np.cos(2 * np.pi * (x + y / 0.75))
    energy = pressure / (GAMMA - 1.0) + 0.5 * density * (u * u + v * v)
    area = _BOX_CELL ** 2
    return tuple(float(np.sum(values)) * area for values in (density, density * u, density * v, energy))


def _check_box(results_by_name):
    results = results_by_name[RUN]
    density, _ = field_values(results, 'density')
    u, _ = field_values(results, 'u_x')
    v, _ = field_values(results, 'u_y')
    pressure, _ = field_values(results, 'pressure')
    area = _BOX_CELL ** 2
    energy = pressure / (GAMMA - 1.0) + 0.5 * density * (u * u + v * v)
    totals = tuple(float(np.sum(values)) * area for values in (density, density * u, density * v, energy))
    initial = _box_initial_totals()
    names = ('mass', 'momentum_x', 'momentum_y', 'energy')
    # momentum totals may be ~0: scale by the mass x the largest initial speed
    scales = (initial[0], initial[0] * 0.3, initial[0] * 0.3, initial[3])
    errors = {name: abs(final - start) / scale for name, final, start, scale in zip(names, totals, initial, scales)}
    return {'measured': totals[0], 'expected': initial[0], 'error': max(errors.values()),
            'tolerance': _CONSERVATION_TOLERANCE, 'details': {'errors': errors}}


# ---- viscous shear wave ----
_SHEAR_CELLS = 64
_SHEAR_CELL = 1.0 / _SHEAR_CELLS
_SHEAR_DENSITY = 1.0
_SHEAR_PRESSURE = 1.0 / GAMMA          # sound speed 1 m/s
_SHEAR_AMPLITUDE = 0.01                # Mach 0.01: linear, viscous heating negligible
_SHEAR_VISCOSITY = 5e-4                # Pa s (nu = 5e-4 m^2/s)
_SHEAR_K = 2.0 * math.pi
_SHEAR_DURATION = 0.5 / (_SHEAR_VISCOSITY / _SHEAR_DENSITY * _SHEAR_K ** 2)   # amplitude down to e^-0.5
_SHEAR_TOLERANCE = 1e-2                # decay rate: HLLC adds no dissipation to a shear mode (S* = 0); central
                                       # viscous fluxes ~(k dx)^2 / 12 ~ 8e-4 at 64 cells per wavelength


def _shear_specs():
    amplitude = repr(_SHEAR_AMPLITUDE)
    return {RUN: gas_model(
        'Self-test: viscous decay of a shear wave (compressible flow)', (1.0, _SHEAR_CELL), _SHEAR_CELL, [
            FeatureSpec('start', 'initial_state', ['all'], {
                'density': _SHEAR_DENSITY, 'velocity_x': 0.0, 'velocity_y': f'{amplitude} * sin(2 * pi * x)',
                'velocity_z': 0.0, 'pressure': _SHEAR_PRESSURE}),
            FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
            FeatureSpec('periodic_y', 'periodic', ['y_lo', 'y_hi'])],
        _SHEAR_DURATION, materials=[gas(viscosity=_SHEAR_VISCOSITY)])}


def _check_shear(results_by_name):
    results = results_by_name[RUN]
    time = final_time(results)
    velocity, x = field_values(results, 'u_y')
    amplitude = 2.0 / x.size * float(np.sum(velocity[:, 0] * np.sin(_SHEAR_K * x)))
    rate = -math.log(amplitude / _SHEAR_AMPLITUDE) / time if amplitude > 0.0 else math.inf
    expected = _SHEAR_VISCOSITY / _SHEAR_DENSITY * _SHEAR_K ** 2
    return {'measured': rate, 'expected': expected, 'error': abs(rate - expected) / expected,
            'tolerance': _SHEAR_TOLERANCE, 'details': {'final_amplitude': amplitude, 'final_time_s': time}}


COMPRESSIBLE_CASES = (
    SelfTestCase(
        name='compressible_sod_shock_tube', label='Compressible flow: Sod shock tube',
        description=(f'compressible_flow (MUSCL-minmod, HLLC, SSP-RK2, cfl 0.4) on {_SOD_CELLS} x 1 cells of a '
                     f'{_SOD_LENGTH:g} m tube (slip faces on y, walls on x), gamma {GAMMA:g}, left (rho, u, p) = '
                     f'{_SOD_LEFT}, right {_SOD_RIGHT}, run to t = {_SOD_DURATION:g} s. Reference: the exact Riemann '
                     'solution at the final step time (Toro: rarefaction, contact, shock); error = max over density, '
                     'pressure (L1 / mean) and u_x (L1 / max); measured = the star-region pressure plateau against '
                     f'p*. Tolerance {_SOD_TOLERANCE:g}.'),
        specs=_sod_specs, check=_check_sod),
    SelfTestCase(
        name='compressible_periodic_conservation', label='Compressible flow: conservation in a periodic box',
        description=(f'compressible_flow on a fully periodic {_BOX_CELLS[0]} x {_BOX_CELLS[1]} box of smooth '
                     'non-uniform density, velocity and pressure, run to t = '
                     f'{_BOX_DURATION:g} s. The finite-volume update conserves mass, both momenta and energy to '
                     'rounding: error = the change of each total (momenta scaled by mass x 0.3 m/s); tolerance '
                     f'{_CONSERVATION_TOLERANCE:g}.'),
        specs=_box_specs, check=_check_box),
    SelfTestCase(
        name='compressible_viscous_shear_wave', label='Compressible flow: viscous decay of a shear wave',
        description=(f'compressible_flow with viscosity {_SHEAR_VISCOSITY:g} Pa s on {_SHEAR_CELLS} x 1 periodic cells: '
                     f'u_y = {_SHEAR_AMPLITUDE:g} sin(2 pi x) at rest density and pressure (sound speed 1 m/s, Mach '
                     f'{_SHEAR_AMPLITUDE:g}). Exact (linearised Navier-Stokes): the shear mode decays as exp(-nu k^2 '
                     't) without pressure coupling. measured = the decay rate of the sin(k x) amplitude; tolerance '
                     f'{_SHEAR_TOLERANCE:g}.'),
        specs=_shear_specs, check=_check_shear),
)


def compressible_parity_case(name, label, wrapped_cases, max_wall_time):
    case = backend_parity_case(name, label, wrapped_cases, max_wall_time=max_wall_time)
    names = ', '.join(wrapped.name for wrapped in wrapped_cases)
    return dataclasses.replace(case, description=(
        f'The compressible_flow cases {names} on solver_defaults.backend cpu (numpy twin of the HLLC kernel, array '
        f'code) and gpu: each case\'s check grades the cpu runs and its measured value must match the gpu run within a '
        f'relative {PARITY_TOLERANCE:g}. Without a usable GPU only the cpu checks count.'))


SELFTEST_CASES_COMPRESSIBLE = COMPRESSIBLE_CASES + (
    compressible_parity_case('compressible_cpu_gpu', 'Compressible flow: CPU backend vs GPU',
                             tuple(case for case in COMPRESSIBLE_CASES if case.name == 'compressible_sod_shock_tube'),
                             max_wall_time=600.0),
)
