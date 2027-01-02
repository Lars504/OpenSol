"""Analytic self-tests of compressible_flow (finite-volume ideal gas): the Sod shock tube against the exact Riemann
solution, discrete mass / momentum / energy conservation in a periodic box, the viscous decay of a shear wave (and a
solid body at the faces of a periodic box against the same body in its middle), an
isothermal atmosphere at rest under gravity (well-balanced source), Couette flow between isothermal walls (viscous
heating profile), a standing sound wave of 0.01 Pa on 1 atm in double precision, and the cpu-vs-gpu parity of the shock
tube and of that wave; registered by definition_compressible.register."""
import dataclasses
import math

import numpy as np

from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cases_named, solver_role
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, SolverSpec, StudySpec)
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


def gas_model(title, size, cell, features, duration, materials=None, settings=None, probe=None, backend=None):
    """Time-dependent compressible_flow model of a 2D box (size_x, size_y) of uniform square cells with a pressure
    gas_probe at `probe` (x, y; default the first cell); backend None = the default."""
    probe = probe or (0.5 * cell, 0.5 * cell)
    defaults = SolverDefaultsSpec() if backend is None else SolverDefaultsSpec(backend=backend)
    return ModelSpec(
        title=title,
        domain=DomainSpec(size_x=size[0], size_y=size[1]),
        solver_defaults=defaults,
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


def column_values(results, component):
    """(float64 values of the first x column (ny,), y centres) of a gas field."""
    data = results.field(f'{GAS}.{component}')
    return np.asarray(data.values, dtype=np.float64)[0], np.asarray(data.y_centers, dtype=np.float64)


def final_time(results):
    """Time of the last step (the probe's last sample)."""
    return float(np.asarray(results.result(GAS, 'probe')['t'], dtype=np.float64)[-1])


# ---- Sod shock tube ----
_SOD_CELLS = 140
_SOD_LENGTH = 1.0                      # m
_SOD_CELL = _SOD_LENGTH / _SOD_CELLS
_SOD_LEFT = (1.0, 0.0, 1.0)            # rho [kg/m^3], u [m/s], p [Pa]
_SOD_RIGHT = (0.125, 0.0, 0.1)
_SOD_DURATION = 0.2                    # s: shock at x ~ 0.85, rarefaction head at ~0.26 (walls untouched)
_SOD_TOLERANCE = 2.5e-2                # L1 error / mean: MUSCL-minmod smears the contact and shock, ~1.2e-2 at 140 cells


def _sod_specs():
    left, right = _SOD_LEFT, _SOD_RIGHT
    return {RUN: gas_model(
        'Self-test: Sod shock tube (compressible flow)', (_SOD_LENGTH, _SOD_CELL), _SOD_CELL, [
            FeatureSpec('start', 'initial_state', ['all'], {
                'density': f'where(x < {0.5 * _SOD_LENGTH!r}, {left[0]!r}, {right[0]!r})',
                'velocity_x': 0.0, 'velocity_y': 0.0, 'velocity_z': 0.0,
                'pressure': f'where(x < {0.5 * _SOD_LENGTH!r}, {left[2]!r}, {right[2]!r})'}),
            FeatureSpec('sides', 'slip_wall', ['y_lo', 'y_hi'])],
        _SOD_DURATION)}                # compressible_cpu_gpu sets the backend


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
_SHEAR_CELLS = 32
_SHEAR_CELL = 1.0 / _SHEAR_CELLS
_SHEAR_DENSITY = 1.0
_SHEAR_PRESSURE = 1.0 / GAMMA          # sound speed 1 m/s
_SHEAR_AMPLITUDE = 0.01                # Mach 0.01: linear, viscous heating negligible
_SHEAR_VISCOSITY = 5e-4                # Pa s (nu = 5e-4 m^2/s)
_SHEAR_K = 2.0 * math.pi
_SHEAR_DURATION = 0.25 / (_SHEAR_VISCOSITY / _SHEAR_DENSITY * _SHEAR_K ** 2)   # amplitude down to e^-0.25
_SHEAR_TOLERANCE = 1e-2                # decay rate: HLLC adds no dissipation to a shear mode (S* = 0); central
                                       # viscous fluxes ~(k dx)^2 / 12 ~ 3.2e-3 at 32 cells per wavelength
# a solid body in a uniform viscous stream, drawn twice in a periodic box: the flow must only shift with it
_BODY_RUNS = {'middle': (5, 4), 'at_faces': (0, 7)}   # run -> first body cell (x, y): inside; on x_lo with gas on x_hi,
                                                       # and one gas cell below y_hi
_BODY_BOX = (16, 12)                   # cells
_BODY_CELLS = 4                        # square body
_BODY_CELL = 1.0 / 16
_BODY_STREAM = (0.3, 0.2)              # m/s (sound speed ~1.18 m/s)
_BODY_DURATION = 0.1                   # s, 11 steps
_BODY_VISCOSITY = 5e-3                 # Pa s
_BODY_TOLERANCE = 1e-5                 # of density, pressure (both 1) and the stream speed: float32 rounding


def _shear_specs():
    amplitude = repr(_SHEAR_AMPLITUDE)
    return {**{name: _body_spec(*first_cell) for name, first_cell in _BODY_RUNS.items()}, RUN: gas_model(
        'Self-test: viscous decay of a shear wave (compressible flow)', (1.0, _SHEAR_CELL), _SHEAR_CELL, [
            FeatureSpec('start', 'initial_state', ['all'], {
                'density': _SHEAR_DENSITY, 'velocity_x': 0.0, 'velocity_y': f'{amplitude} * sin(2 * pi * x)',
                'velocity_z': 0.0, 'pressure': _SHEAR_PRESSURE}),
            FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
            FeatureSpec('periodic_y', 'periodic', ['y_lo', 'y_hi'])],
        _SHEAR_DURATION, materials=[gas(viscosity=_SHEAR_VISCOSITY)], backend='cpu')}   # ~1000 steps of 32 cells:
                                                                                        # launch-bound on the gpu


def _body_spec(first_x, first_y):
    x0, y0, side = first_x * _BODY_CELL, first_y * _BODY_CELL, _BODY_CELLS * _BODY_CELL
    spec = gas_model(
        'Self-test: solid body in a periodic box (compressible flow)', tuple(count * _BODY_CELL for count in _BODY_BOX),
        _BODY_CELL, [
            FeatureSpec('start', 'initial_state', ['all'], {
                'density': 1.0, 'velocity_x': _BODY_STREAM[0], 'velocity_y': _BODY_STREAM[1], 'velocity_z': 0.0,
                'pressure': 1.0}),
            FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
            FeatureSpec('periodic_y', 'periodic', ['y_lo', 'y_hi'])],
        _BODY_DURATION, materials=[gas(viscosity=_BODY_VISCOSITY), MaterialSpec('solid', selection=['body'])],
        probe=(0.75 * _BODY_BOX[0] * _BODY_CELL, 0.5 * _BODY_CELL), backend='cpu')
    spec.geometry.append(GeometrySpec('body', 'rectangle', {'x0': x0, 'y0': y0, 'x1': x0 + side, 'y1': y0 + side}))
    return spec


def _body_shift_errors(results_by_name):
    """{field: largest difference of the two body runs, the one at the faces shifted back, over the field's scale}."""
    shift = tuple(np.subtract(_BODY_RUNS['middle'], _BODY_RUNS['at_faces']))
    errors = {}
    for component, scale in (('density', 1.0), ('pressure', 1.0), ('u_x', _BODY_STREAM[0]), ('u_y', _BODY_STREAM[0])):
        expected, moved = (field_values(results_by_name[run], component)[0] for run in ('middle', 'at_faces'))
        errors[component] = float(np.max(np.abs(np.roll(moved, shift, axis=(0, 1)) - expected))) / scale
    return errors


def _check_shear(results_by_name):
    results = results_by_name[RUN]
    time = final_time(results)
    velocity, x = field_values(results, 'u_y')
    amplitude = 2.0 / x.size * float(np.sum(velocity[:, 0] * np.sin(_SHEAR_K * x)))
    rate = -math.log(amplitude / _SHEAR_AMPLITUDE) / time if amplitude > 0.0 else math.inf
    expected = _SHEAR_VISCOSITY / _SHEAR_DENSITY * _SHEAR_K ** 2
    checks = SubChecks()
    checks.add_relative('decay_rate', rate, expected, _SHEAR_TOLERANCE)
    for component, error in _body_shift_errors(results_by_name).items():
        checks.add_error(f'body_shift_{component}', error, _BODY_TOLERANCE)
    return checks.result(final_amplitude=amplitude, final_time_s=time)


# ---- isothermal atmosphere at rest ----
_GAS_CONSTANT = 287.0                  # J/(kg K): = gas()
_ATMOSPHERE_CELLS = 50
_ATMOSPHERE_HEIGHT = 1.0e4             # m: 1.1 scale heights, b = g dx / (2 R T) ~ 0.011 per cell
_ATMOSPHERE_CELL = _ATMOSPHERE_HEIGHT / _ATMOSPHERE_CELLS
_ATMOSPHERE_GRAVITY = -9.81            # m/s^2 along y
_ATMOSPHERE_TEMPERATURE = 300.0        # K
_ATMOSPHERE_PRESSURE = 1.0e5           # Pa at y = 0
_ATMOSPHERE_DURATION = 100.0           # s: ~3.5 acoustic crossings (sound speed ~347 m/s)
_ATMOSPHERE_TOLERANCE = 1e-5           # Mach and relative p / rho deviation: float32 rounding only (a non-balanced
                                       # MUSCL source leaves ~(g dx / R T)^2 ~ 5e-4 relative, Mach ~1e-4)


def _atmosphere_profile(y):
    """(pressure, density) of the isothermal hydrostatic atmosphere at heights y."""
    rt = _GAS_CONSTANT * _ATMOSPHERE_TEMPERATURE
    pressure = _ATMOSPHERE_PRESSURE * np.exp(_ATMOSPHERE_GRAVITY * np.asarray(y, dtype=np.float64) / rt)
    return pressure, pressure / rt


def _atmosphere_specs():
    rt = repr(_GAS_CONSTANT * _ATMOSPHERE_TEMPERATURE)
    pressure = f'{_ATMOSPHERE_PRESSURE!r} * exp({_ATMOSPHERE_GRAVITY!r} * y / {rt})'
    return {RUN: gas_model(
        'Self-test: isothermal atmosphere at rest (compressible flow)', (_ATMOSPHERE_CELL, _ATMOSPHERE_HEIGHT),
        _ATMOSPHERE_CELL, [
            FeatureSpec('start', 'initial_state', ['all'], {
                'density': f'{pressure} / {rt}', 'velocity_x': 0.0, 'velocity_y': 0.0, 'velocity_z': 0.0,
                'pressure': pressure}),
            FeatureSpec('ends', 'wall', ['y_lo', 'y_hi']),
            FeatureSpec('sides', 'slip_wall', ['x_lo', 'x_hi'])],
        _ATMOSPHERE_DURATION, settings={'gravity_y': _ATMOSPHERE_GRAVITY},
        backend='cpu')}                # ~800 steps of 50 cells: launch-bound on the gpu


def _check_atmosphere(results_by_name):
    results = results_by_name[RUN]
    pressure, y = column_values(results, 'pressure')
    density, _ = column_values(results, 'density')
    u_x, _ = column_values(results, 'u_x')
    u_y, _ = column_values(results, 'u_y')
    exact_p, exact_rho = _atmosphere_profile(y)
    sound = math.sqrt(GAMMA * _GAS_CONSTANT * _ATMOSPHERE_TEMPERATURE)
    errors = {'mach': float(np.max(np.hypot(u_x, u_y))) / sound,
              'pressure': float(np.max(np.abs(pressure / exact_p - 1.0))),
              'density': float(np.max(np.abs(density / exact_rho - 1.0)))}
    return {'measured': errors['mach'], 'expected': 0.0, 'error': max(errors.values()),
            'tolerance': _ATMOSPHERE_TOLERANCE, 'details': {'errors': errors, 'final_time_s': final_time(results)}}


# ---- Couette flow between isothermal walls ----
_COUETTE_CELLS = 10
_COUETTE_CELL = 2.5e-7                 # m: the acoustic and viscous step limits about equal (cell Reynolds ~ 5)
_COUETTE_GAP = _COUETTE_CELLS * _COUETTE_CELL
_COUETTE_SPEED = 100.0                 # m/s of the y_hi wall along x (Mach 0.29)
_COUETTE_WALL_TEMPERATURE = 300.0      # K, both walls
_COUETTE_PRESSURE = 1.0e5              # Pa
_COUETTE_VISCOSITY = 1.8e-5            # Pa s
_COUETTE_PRANDTL = 0.71
_COUETTE_HEAT_CAPACITY = GAMMA * _GAS_CONSTANT / (GAMMA - 1.0)
_COUETTE_RISE = _COUETTE_PRANDTL * _COUETTE_SPEED ** 2 / (8.0 * _COUETTE_HEAT_CAPACITY)   # K, ~0.88 at mid-gap
_COUETTE_DIFFUSIVITY = (_COUETTE_VISCOSITY * _COUETTE_WALL_TEMPERATURE * _GAS_CONSTANT
                        / (_COUETTE_PRESSURE * _COUETTE_PRANDTL))                       # alpha = nu / Pr, m^2/s
_COUETTE_DURATION = 10.0 * _COUETTE_GAP ** 2 / (math.pi ** 2 * _COUETTE_DIFFUSIVITY)    # slowest mode e^-10
_COUETTE_TOLERANCE = 3e-2              # of the mid-gap rise: the ghost 2 T_w - T is O(dx^2) off on the quadratic
                                       # profile (~1 / N^2), plus float32 energy rounding (~1e-3)


def _couette_specs():
    density = repr(_COUETTE_PRESSURE / (_GAS_CONSTANT * _COUETTE_WALL_TEMPERATURE))
    return {RUN: gas_model(
        'Self-test: Couette flow between isothermal walls (compressible flow)', (_COUETTE_CELL, _COUETTE_GAP),
        _COUETTE_CELL, [
            FeatureSpec('start', 'initial_state', ['all'], {
                'density': density, 'velocity_x': f'{_COUETTE_SPEED!r} * y / {_COUETTE_GAP!r}', 'velocity_y': 0.0,
                'velocity_z': 0.0, 'pressure': _COUETTE_PRESSURE}),
            FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
            FeatureSpec('still', 'isothermal_wall', ['y_lo'], {
                'temperature': _COUETTE_WALL_TEMPERATURE, 'velocity_x': 0.0, 'velocity_y': 0.0, 'velocity_z': 0.0}),
            FeatureSpec('moving', 'isothermal_wall', ['y_hi'], {
                'temperature': _COUETTE_WALL_TEMPERATURE, 'velocity_x': _COUETTE_SPEED, 'velocity_y': 0.0,
                'velocity_z': 0.0})],
        _COUETTE_DURATION, materials=[gas(viscosity=_COUETTE_VISCOSITY)], settings={'prandtl': _COUETTE_PRANDTL},
        backend='cpu')}                # ~1300 steps of 10 cells: launch-bound on the gpu


def _check_couette(results_by_name):
    results = results_by_name[RUN]
    temperature, y = column_values(results, 'temperature')
    velocity, _ = column_values(results, 'u_x')
    eta = y / _COUETTE_GAP
    exact = _COUETTE_WALL_TEMPERATURE + 4.0 * _COUETTE_RISE * eta * (1.0 - eta)
    errors = {'temperature': float(np.max(np.abs(temperature - exact))) / _COUETTE_RISE,
              'velocity': float(np.max(np.abs(velocity - _COUETTE_SPEED * eta))) / _COUETTE_SPEED}
    middle = int(np.argmin(np.abs(eta - 0.5)))
    return {'measured': float(temperature[middle]) - _COUETTE_WALL_TEMPERATURE,
            'expected': float(exact[middle]) - _COUETTE_WALL_TEMPERATURE, 'error': max(errors.values()),
            'tolerance': _COUETTE_TOLERANCE, 'details': {'errors': errors, 'final_time_s': final_time(results),
                                                         'peak_rise_K': _COUETTE_RISE}}


# ---- standing wave of small pressure differences (double precision) ----
_WAVE_CELLS = 64
_WAVE_CELL = 1.0 / _WAVE_CELLS         # closed tube of 1 m
_WAVE_BACKGROUND = 101325.0            # Pa: float32 spacing 7.8e-3 Pa
_WAVE_DENSITY = 1.2                    # kg/m^3
_WAVE_AMPLITUDE = 0.01                 # Pa
_WAVE_PERIOD = 2.0 / math.sqrt(GAMMA * _WAVE_BACKGROUND / _WAVE_DENSITY)   # s, of the first mode
_WAVE_TOLERANCE = 1e-2                 # of the amplitude: minmod flattens the crests, ~3.5e-3 in double; state, fluxes,
                                       # initial or output values rounded to float32 leave > 0.2


def _wave_specs():
    spec = gas_model(
        'Self-test: sound wave of 0.01 Pa in a closed tube (compressible flow, double precision)', (1.0, _WAVE_CELL),
        _WAVE_CELL, [
            FeatureSpec('start', 'initial_state', ['all'], {
                'density': _WAVE_DENSITY, 'velocity_x': 0.0, 'velocity_y': 0.0, 'velocity_z': 0.0,
                'pressure': f'{_WAVE_BACKGROUND!r} + {_WAVE_AMPLITUDE!r} * cos(pi * x)'}),
            FeatureSpec('periodic_y', 'periodic', ['y_lo', 'y_hi'])],
        _WAVE_PERIOD, settings={'reference_pressure': _WAVE_BACKGROUND})   # compressible_cpu_gpu sets the backend
    spec.physics[0].features[-1].params['component'] = 'pressure_gauge'
    spec.solvers = [SolverSpec('fp64_state', 'explicit_kernels', {'precision': 'double'})]
    spec.physics[0].solvers = {'stepper': 'fp64_state'}
    return {RUN: spec}


def _check_wave(results_by_name):
    results = results_by_name[RUN]
    precision = solver_role(results, GAS, 'stepper').get('precision')
    if precision != 'double':
        raise ValueError(f"expected the stepper to run double, summary 'solvers' records {precision!r}")
    values, x = field_values(results, 'pressure_gauge')
    exact = (_WAVE_AMPLITUDE * np.cos(math.pi * x)) * math.cos(2.0 * math.pi * final_time(results) / _WAVE_PERIOD)
    probe = float(np.asarray(results.result(GAS, 'probe')['values'], dtype=np.float64)[-1])   # the first cell
    errors = {'field': float(np.max(np.abs(values[:, 0] - exact))) / _WAVE_AMPLITUDE,
              'probe': abs(probe - float(exact[0])) / _WAVE_AMPLITUDE}
    return {'measured': probe, 'expected': float(exact[0]), 'error': max(errors.values()), 'tolerance': _WAVE_TOLERANCE,
            'details': {'errors': errors, 'final_time_s': final_time(results)}}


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
        description=(f'compressible_flow (cpu backend) with viscosity {_SHEAR_VISCOSITY:g} Pa s on {_SHEAR_CELLS} x 1 '
                     'periodic cells: '
                     f'u_y = {_SHEAR_AMPLITUDE:g} sin(2 pi x) at rest density and pressure (sound speed 1 m/s, Mach '
                     f'{_SHEAR_AMPLITUDE:g}). Exact (linearised Navier-Stokes): the shear mode decays as exp(-nu k^2 '
                     't) without pressure coupling. decay_rate = that of the sin(k x) amplitude; tolerance '
                     f'{_SHEAR_TOLERANCE:g}. body_shift: two short runs of a solid body in a viscous stream on '
                     f'{_BODY_BOX[0]} x {_BODY_BOX[1]} periodic cells, the body in the middle or at the periodic faces '
                     '(gas on the other side, or one gas cell between): the same flow, shifted; tolerance '
                     f'{_BODY_TOLERANCE:g}.'),
        specs=_shear_specs, check=_check_shear),
    SelfTestCase(
        name='compressible_hydrostatic_atmosphere', label='Compressible flow: isothermal atmosphere at rest',
        description=(f'compressible_flow (cpu backend, Euler) on a 1 x {_ATMOSPHERE_CELLS} column {_ATMOSPHERE_HEIGHT:g} m high, '
                     f'gravity_y = {_ATMOSPHERE_GRAVITY:g} m/s^2, walls at both ends, started at the isothermal '
                     f'hydrostatic state p = {_ATMOSPHERE_PRESSURE:g} exp(g y / (R T)), rho = p / (R T), T = '
                     f'{_ATMOSPHERE_TEMPERATURE:g} K, run to t = {_ATMOSPHERE_DURATION:g} s. The well-balanced source '
                     '(local isothermal hydrostatic reconstruction, hydrostatic wall ghosts) keeps it at rest to '
                     'rounding: error = max of the largest Mach number and the relative pressure / density '
                     f'deviation; tolerance {_ATMOSPHERE_TOLERANCE:g} (a non-balanced scheme reaches ~1e-4).'),
        specs=_atmosphere_specs, check=_check_atmosphere),
    SelfTestCase(
        name='compressible_isothermal_couette', label='Compressible flow: Couette flow between isothermal walls',
        description=(f'compressible_flow (cpu backend) with viscosity {_COUETTE_VISCOSITY:g} Pa s, Prandtl '
                     f'{_COUETTE_PRANDTL:g} on 1 x {_COUETTE_CELLS} cells across a {_COUETTE_GAP:g} m gap (periodic '
                     f'x), isothermal walls at {_COUETTE_WALL_TEMPERATURE:g} K, y_hi sliding at {_COUETTE_SPEED:g} m/s; started from the '
                     'linear velocity at the wall temperature and run 10 / pi^2 thermal diffusion times. Exact '
                     '(constant mu and k, uniform pressure): u = U y / H, T = T_w + Pr U^2 / (2 c_p) (y / H)(1 - y / '
                     'H) (viscous heating conducted to both walls). error = max of the temperature deviation / the '
                     'mid-gap rise and the velocity deviation / U; measured = the mid-gap rise; tolerance '
                     f'{_COUETTE_TOLERANCE:g}.'),
        specs=_couette_specs, check=_check_couette),
    SelfTestCase(
        name='compressible_small_pressure_wave', label='Compressible flow: sound wave of 0.01 Pa in double precision',
        description=(f'compressible_flow with the stepper at precision double on {_WAVE_CELLS} x 1 cells of a closed '
                     f'1 m tube: pressure {_WAVE_BACKGROUND:g} + {_WAVE_AMPLITUDE:g} cos(pi x) Pa at rest, one period. '
                     'Linear acoustics: p - p0 = A cos(pi x) cos(omega t). error = max of the deviations of the field '
                     'pressure_gauge (setting reference_pressure) and of its probe in the first cell, over the '
                     f'amplitude; tolerance {_WAVE_TOLERANCE:g} (single precision is off by more than the amplitude). '
                     "Raises unless summary 'solvers' records the stepper precision double."),
        specs=_wave_specs, check=_check_wave),
)


def compressible_parity_case(name, label, wrapped_cases, max_wall_time):
    case = backend_parity_case(name, label, wrapped_cases, max_wall_time=max_wall_time)
    names = ', '.join(wrapped.name for wrapped in wrapped_cases)
    return dataclasses.replace(case, description=(
        f'The compressible_flow cases {names} on solver_defaults.backend cpu (numpy twin of the HLLC kernel, array '
        f'code) and gpu: each case\'s check grades the cpu runs and its measured value must match the gpu run within a '
        f'relative {PARITY_TOLERANCE:g}. Without a usable GPU only the cpu checks count.'))


# run only inside compressible_cpu_gpu (both backends): the kernel in float32 and in float64
_PARITY_NAMES = ('compressible_sod_shock_tube', 'compressible_small_pressure_wave')
SELFTEST_CASES_COMPRESSIBLE = (
    *(case for case in COMPRESSIBLE_CASES if case.name not in _PARITY_NAMES),
    compressible_parity_case('compressible_cpu_gpu', 'Compressible flow: CPU backend vs GPU',
                             cases_named(COMPRESSIBLE_CASES, *_PARITY_NAMES), max_wall_time=600.0),
)
