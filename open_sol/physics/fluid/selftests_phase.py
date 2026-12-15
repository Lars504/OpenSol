"""Analytic self-tests of the laminar_flow two-fluid phase field (multiphase 'phase_field', solver_phase): the Laplace
pressure of a 2D drop, two-layer Couette flow with a viscosity contrast; with a density ratio: a hydrostatic column under
air, a standing gravity wave against the two-layer dispersion relation and a sessile drop's contact angle (circular
cap); plus their cpu-vs-gpu parity; registered by definition.register."""
import dataclasses
import math

import numpy as np

from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import cases_named
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from ..em.selftests_backend import PARITY_TOLERANCE, backend_parity_case
from .selftests3d import damped_frequency_fit, layered_couette_profile, two_layer_wave_frequency

FLUID_TYPE_NAME = 'laminar_flow'   # = definition.FLUID_TYPE_NAME (selftests never import the definition)
_FLUID = 'fluid'
_RUN = 'run'
_CELL = 1e-4                       # m, uniform square cells
_VISCOSITY = 1e-3                  # Pa s
_DENSITY = 1000.0                  # kg/m^3
_KINEMATIC = _VISCOSITY / _DENSITY
_WIDTH = 4.0                       # interface_width [cells]
_MASS_TOLERANCE = 1e-4             # relative change of sum(phi): conservative face fluxes, float32 rounding only


def _lattice_dt(relaxation_time, viscosity=_VISCOSITY):
    """dt_lbm [s] of a kinematic viscosity viscosity / _DENSITY at relaxation_time."""
    return (relaxation_time - 0.5) * _CELL ** 2 * _DENSITY / (3.0 * viscosity)


def _sigma(dt, lattice_value=0.01):
    """Surface tension [N/m per unit z length] of `lattice_value` in lattice units (sigma dt^2 / (rho1 dx^3))."""
    return lattice_value * _DENSITY * _CELL ** 3 / dt ** 2


# Laplace drop: periodic square, density and viscosity matched
_LAPLACE_CELLS = 48
_LAPLACE_RADIUS = 12.0             # cells
_LAPLACE_DT = _lattice_dt(1.0)
_LAPLACE_SIGMA = _sigma(_LAPLACE_DT)
_LAPLACE_STEPS = 3000              # ~15 capillary times mu R / sigma; sound crosses the box ~50 times
_LAPLACE_TOLERANCE = 5e-2          # diffuse interface (W / R = 1/3) and the radius from the phase area
# two-layer Couette flow: viscosity contrast, one density
_LAYER_CELLS = (4, 12)
_LAYER_RATIO = 4.0                 # second_viscosity / material viscosity
_LAYER_DT = _lattice_dt(1.0, viscosity=_LAYER_RATIO * _VISCOSITY)   # the more viscous fluid at tau 1
_LAYER_VELOCITY = 0.02 * _CELL / _LAYER_DT   # m/s (0.02 in lattice units)
_LAYER_STEPS = 1700                # ~7 decay times of the slowest shear mode
_LAYER_TOLERANCE = 2e-2            # second order across the diffuse interface (cell-wise viscosity vs the quadrature)
# density ratio (both fluids with the kinematic viscosity of the material: mu_2 = rho_2 nu)
_HYDRO_CELLS = (4, 20)
_HYDRO_LEVEL = 12.0               # cells: the water surface (water below, air above)
_HYDRO_RATIO = 1e-3                # rho_2 / rho_1 (water / air)
_HYDRO_DT = _lattice_dt(1.0)
_HYDRO_G = 1e-4 * _CELL / _HYDRO_DT ** 2      # m/s^2 (1e-4 in lattice units)
_HYDRO_STEPS = 2400               # the lowest acoustic mode of the column decays as exp(-nu k^2 t) ~ 1e-4 by then
_HYDRO_TOLERANCE = 1e-2            # pressure (second order over the 4-cell interface) and spurious speed / sqrt(g h)
_WAVE_CELLS = (64, 32)             # one wavelength along x (periodic), water 16 cells deep under 16 cells of air
_WAVE_DEPTH = 16.0                 # cells (slip bottom at y = 0)
_WAVE_AMPLITUDE = 0.75             # cells (a k ~ 0.07: linear)
_WAVE_RATIO = 1e-3
_WAVE_TAU = 0.55                   # low viscosity: viscous damping 2 nu k^2 ~ 0.3 per period
_WAVE_DT = _lattice_dt(_WAVE_TAU)
_WAVE_G = 4.4e-4 * _CELL / _WAVE_DT ** 2      # m/s^2 (4.4e-4 lattice: period ~1000 lattice steps)
_WAVE_STEPS = 5000
_WAVE_TOLERANCE = 3e-2             # the diffuse interface (W = 4 cells vs the 16-cell depth), weak nonlinearity, damping
_SESSILE_CELLS = (40, 28)          # a half drop: symmetry (slip) face x_lo, the wall y_lo, slip x_hi / y_hi
_SESSILE_RADIUS = 16.0             # cells: the starting half disc (90 degrees)
_SESSILE_ANGLE = 60.0              # degrees through the drop (equilibrium base half-width ~22 cells, height ~13)
_SESSILE_RATIO = 0.1
_SESSILE_DT = _lattice_dt(1.0)
_SESSILE_SIGMA = _sigma(_SESSILE_DT)
_SESSILE_STEPS = 12000             # ~30 capillary times mu R / sigma
_SESSILE_TOLERANCE = 8e-2          # relative: ~5 degrees (diffuse contact line on a flat wall)


def _phase_model(title, cells, features, settings, steps, dt, geometry=()):
    """Transient laminar_flow phase-field model of cells x _CELL (time-dependent study of `steps` lattice steps of dt)."""
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=cells[0] * _CELL, size_y=cells[1] * _CELL),
        geometry=list(geometry),
        materials=[MaterialSpec('liquid', properties={'viscosity': _VISCOSITY, 'rho': _DENSITY}, selection=['all'])],
        physics=[PhysicsSpec(_FLUID, FLUID_TYPE_NAME, settings={'time_mode': 'transient', 'multiphase': 'phase_field',
                                                               'interface_width': _WIDTH, **settings},
                             features=list(features))],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': steps * dt}))


def _two_phase_settings(ratio, **extra):
    return {'second_density': ratio * _DENSITY, 'second_viscosity': ratio * _DENSITY * _KINEMATIC, **extra}


def _tanh_phase(distance):
    """Equilibrium profile phi(distance into phase 1 [m]) of interface width _WIDTH cells (numpy)."""
    return 0.5 + 0.5 * np.tanh(2.0 * distance / (_WIDTH * _CELL))


def _tanh_expression(distance):
    """The equilibrium profile as a feature expression of a distance expression [m]."""
    return f'0.5 + 0.5 * tanh(2 * ({distance}) / {_WIDTH * _CELL!r})'


def _field(results, component):
    """(float64 window values, x centres, y centres) of a fluid field."""
    data = results.field(f'{_FLUID}.{component}')
    return (np.asarray(data.values, dtype=np.float64), np.asarray(data.x_centers, dtype=np.float64),
            np.asarray(data.y_centers, dtype=np.float64))


def _mass_error(phase, start, tolerance):
    """Relative change of sum(phi), scaled so that _MASS_TOLERANCE meets the case tolerance."""
    return abs(float(np.sum(phase)) - start) / start * tolerance / _MASS_TOLERANCE


def _centres(count):
    return (np.arange(count) + 0.5) * _CELL


# ---- Laplace drop ----
def _laplace_specs():
    centre = repr(0.5 * _LAPLACE_CELLS * _CELL)
    distance = f'{_LAPLACE_RADIUS * _CELL!r} - sqrt((x - {centre})**2 + (y - {centre})**2)'
    return {_RUN: _phase_model(
        'Self-test: Laplace pressure of a 2D drop (laminar flow, phase field)', (_LAPLACE_CELLS, _LAPLACE_CELLS),
        [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
         FeatureSpec('periodic_y', 'periodic', ['y_lo', 'y_hi']),
         FeatureSpec('drop', 'initial_phase', ['all'], {'phase': _tanh_expression(distance)})],
        {'surface_tension': _LAPLACE_SIGMA, 'phase_mobility': 0.05, 'second_viscosity': _VISCOSITY},
        _LAPLACE_STEPS, _LAPLACE_DT)}


def _check_laplace(results_by_name):
    """Pressure jump between the inside (phi > 0.99) and the outside (phi < 0.01) against sigma / R (2D), R from the
    phase area; and phase conservation against the start."""
    results = results_by_name[_RUN]
    phase, _, _ = _field(results, 'phase')
    pressure, _, _ = _field(results, 'pressure')
    speed, _, _ = _field(results, 'u_abs')
    radius = math.sqrt(float(np.sum(phase)) / math.pi) * _CELL
    expected = _LAPLACE_SIGMA / radius
    inside, outside = phase > 0.99, phase < 0.01
    if not inside.any() or not outside.any():
        return {'measured': math.nan, 'expected': expected, 'error': math.inf, 'tolerance': _LAPLACE_TOLERANCE,
                'details': {'phase_min': float(phase.min()), 'phase_max': float(phase.max())}}
    jump = float(np.mean(pressure[inside]) - np.mean(pressure[outside]))
    centres = _centres(_LAPLACE_CELLS) - 0.5 * _LAPLACE_CELLS * _CELL
    distance = np.sqrt(centres[:, None] ** 2 + centres[None, :] ** 2)
    start = float(np.sum(_tanh_phase(_LAPLACE_RADIUS * _CELL - distance)))
    errors = {'laplace': abs(jump - expected) / expected, 'mass': _mass_error(phase, start, _LAPLACE_TOLERANCE)}
    return {'measured': jump, 'expected': expected, 'error': max(errors.values()), 'tolerance': _LAPLACE_TOLERANCE,
            'details': {'errors (mass scaled to the tolerance)': errors, 'radius_m': radius,
                        'peak_spurious_speed_m_per_s': float(np.max(speed)),
                        'capillary_speed_m_per_s': _LAPLACE_SIGMA / _VISCOSITY}}


# ---- two-layer Couette flow ----
def _layer_specs():
    middle = repr(0.5 * _LAYER_CELLS[1] * _CELL)
    return {_RUN: _phase_model(
        'Self-test: two-layer Couette flow (laminar flow, phase field, viscosity contrast)', _LAYER_CELLS,
        [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
         FeatureSpec('fixed', 'wall', ['y_lo']),
         FeatureSpec('moving', 'wall', ['y_hi'], {'tangential_velocity': _LAYER_VELOCITY}),
         FeatureSpec('layers', 'initial_phase', ['all'], {'phase': _tanh_expression(f'{middle} - y')})],
        {'surface_tension': 0.0, 'phase_mobility': 0.02, 'second_viscosity': _LAYER_RATIO * _VISCOSITY},
        _LAYER_STEPS, _LAYER_DT)}


def _layer_viscosity(y):
    """Dynamic viscosity of the start profile: linear in phi, one density."""
    phase = _tanh_phase(0.5 * _LAYER_CELLS[1] * _CELL - y)
    return phase * _VISCOSITY + (1.0 - phase) * _LAYER_RATIO * _VISCOSITY


def _check_layer(results_by_name):
    """u_x against the uniform-stress profile of the tanh viscosity, u_y against 0 (over the wall speed); the phase
    conserved."""
    results = results_by_name[_RUN]
    height = _LAYER_CELLS[1] * _CELL
    velocity_x, _, y = _field(results, 'u_x')
    velocity_y, _, _ = _field(results, 'u_y')
    expected = layered_couette_profile(y, height, _LAYER_VELOCITY, _layer_viscosity)
    phase, _, _ = _field(results, 'phase')
    start = float(np.sum(_tanh_phase(0.5 * height - y))) * _LAYER_CELLS[0]
    errors = {'u_x': float(np.max(np.abs(velocity_x - expected[None, :]))) / _LAYER_VELOCITY,
              'u_y': float(np.max(np.abs(velocity_y))) / _LAYER_VELOCITY,
              'mass': _mass_error(phase, start, _LAYER_TOLERANCE)}
    interface = float(np.interp(0.5, np.mean(phase, axis=0)[::-1], y[::-1]))
    return {'measured': float(np.mean(velocity_x)), 'expected': float(np.mean(expected)),
            'error': max(errors.values()), 'tolerance': _LAYER_TOLERANCE,
            'details': {'errors (mass scaled to the tolerance)': errors, 'interface_y_m': interface,
                        'expected_interface_y_m': 0.5 * height, 'single_fluid_mean_m_per_s': 0.5 * _LAYER_VELOCITY}}


# ---- hydrostatic column ----
def _hydrostatic_specs():
    return {_RUN: _phase_model(
        'Self-test: hydrostatic water column under air (laminar flow, phase field, density ratio)', _HYDRO_CELLS,
        [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
         FeatureSpec('water', 'initial_phase', ['all'], {'phase': _tanh_expression(f'{_HYDRO_LEVEL * _CELL!r} - y')})],
        _two_phase_settings(_HYDRO_RATIO, surface_tension=0.0, phase_mobility=0.02, gravity_y=-_HYDRO_G),
        _HYDRO_STEPS, _HYDRO_DT)}


def _check_hydrostatic(results_by_name):
    """Column pressure against the hydrostatic quadrature of rho(phi) g of the measured phase (both relative to their
    means: a closed box fixes no level), over rho1 g h; the spurious speed over sqrt(g h)."""
    results = results_by_name[_RUN]
    phase_field, _, y = _field(results, 'phase')
    pressure_field, _, _ = _field(results, 'pressure')
    speed, _, _ = _field(results, 'u_abs')
    phase, pressure = np.mean(phase_field, axis=0), np.mean(pressure_field, axis=0)
    clipped = np.clip(phase, 0.0, 1.0)
    density = _DENSITY * (clipped + (1.0 - clipped) * _HYDRO_RATIO)
    expected = np.concatenate(([0.0], np.cumsum(-0.5 * (density[1:] + density[:-1]) * np.diff(y)))) * _HYDRO_G
    expected -= np.mean(expected)
    measured = pressure - np.mean(pressure)
    depth = _HYDRO_LEVEL * _CELL
    scale = _DENSITY * _HYDRO_G * depth
    errors = {'pressure': float(np.max(np.abs(measured - expected))) / scale,
              'speed': float(np.max(speed)) / math.sqrt(_HYDRO_G * depth)}
    return {'measured': float(measured[0] - measured[-1]), 'expected': float(expected[0] - expected[-1]),
            'error': max(errors.values()), 'tolerance': _HYDRO_TOLERANCE,
            'details': {'errors': errors, 'surface_y_m': float(np.interp(0.5, phase[::-1], y[::-1])),
                        'expected_surface_y_m': depth, 'water_head_Pa': scale}}


# ---- standing gravity wave ----
def _wave_k():
    return 2.0 * math.pi / (_WAVE_CELLS[0] * _CELL)


def _wave_specs():
    surface = f'({_WAVE_DEPTH * _CELL!r} + {_WAVE_AMPLITUDE * _CELL!r} * cos({_wave_k()!r} * x))'
    phase = _tanh_expression(f'{surface} - y')
    point = GeometrySpec('bottom_point', 'point', {'x': 0.5 * _CELL, 'y': 0.5 * _CELL})
    return {_RUN: _phase_model(
        'Self-test: standing gravity wave under air (laminar flow, phase field, density ratio)', _WAVE_CELLS,
        [FeatureSpec('periodic_x', 'periodic', ['x_lo', 'x_hi']),
         FeatureSpec('bottom', 'slip_wall', ['y_lo']),
         FeatureSpec('lid', 'slip_wall', ['y_hi']),
         FeatureSpec('water', 'initial_phase', ['all'], {'phase': phase}),
         FeatureSpec('hydrostatic', 'initial_velocity', ['all'],
                     {'u_x': 0.0, 'u_y': 0.0, 'pressure': f'{_DENSITY * _WAVE_G!r} * ({surface} - y) * ({phase})'}),
         FeatureSpec('probe', 'flow_probe', ['bottom_point'], {'component': 'pressure'})],
        _two_phase_settings(_WAVE_RATIO, surface_tension=0.0, phase_mobility=0.02, gravity_y=-_WAVE_G,
                            relaxation_time=_WAVE_TAU),
        _WAVE_STEPS, _WAVE_DT, geometry=(point,))}


def _check_wave(results_by_name):
    """Angular frequency of the bottom pressure under the crest (damped-sinusoid fit) against the two-layer linear
    dispersion relation; phase conservation."""
    results = results_by_name[_RUN]
    probe = results.result(_FLUID, 'probe')
    times = np.asarray(probe['t'], dtype=np.float64)
    values = np.asarray(probe['values'], dtype=np.float64)
    k = _wave_k()
    depth = _WAVE_DEPTH * _CELL
    expected = two_layer_wave_frequency(_WAVE_G, k, depth, (_WAVE_CELLS[1] - _WAVE_DEPTH) * _CELL, _WAVE_RATIO)
    measured = damped_frequency_fit(times, values, expected, 2.0 * _KINEMATIC * k * k)
    phase, x, y = _field(results, 'phase')
    surface = depth + _WAVE_AMPLITUDE * _CELL * np.cos(k * x)
    start = float(np.sum(_tanh_phase(surface[:, None] - y[None, :])))
    errors = {'frequency': abs(measured - expected) / expected, 'mass': _mass_error(phase, start, _WAVE_TOLERANCE)}
    return {'measured': measured, 'expected': expected, 'error': max(errors.values()), 'tolerance': _WAVE_TOLERANCE,
            'details': {'errors (mass scaled to the tolerance)': errors,
                        'free_surface_omega_rad_per_s': math.sqrt(_WAVE_G * k * math.tanh(k * depth)),
                        'shallow_water_omega_rad_per_s': k * math.sqrt(_WAVE_G * depth),
                        'samples': int(times.size)}}


# ---- sessile drop ----
def _sessile_specs():
    distance = f'{_SESSILE_RADIUS * _CELL!r} - sqrt(x**2 + y**2)'
    return {_RUN: _phase_model(
        'Self-test: sessile drop contact angle (laminar flow, phase field, density ratio)', _SESSILE_CELLS,
        [FeatureSpec('symmetry', 'slip_wall', ['x_lo', 'x_hi', 'y_hi']),
         FeatureSpec('drop', 'initial_phase', ['all'], {'phase': _tanh_expression(distance)})],
        _two_phase_settings(_SESSILE_RATIO, surface_tension=_SESSILE_SIGMA, phase_mobility=0.05,
                            contact_angle=_SESSILE_ANGLE),
        _SESSILE_STEPS, _SESSILE_DT)}


def circular_cap_angle(area_m2, height):
    """Contact angle [deg] of a circular cap (2D drop) of area A and height h on a plane: A = R^2 (theta - sin theta
    cos theta), h = R (1 - cos theta); A / h^2 falls monotonically in theta (bisection)."""
    ratio = area_m2 / (height * height)
    low, high = 1e-6, math.pi - 1e-6
    for _ in range(100):
        theta = 0.5 * (low + high)
        if (theta - math.sin(theta) * math.cos(theta)) / (1.0 - math.cos(theta)) ** 2 > ratio:
            low = theta
        else:
            high = theta
    return math.degrees(0.5 * (low + high))


def _check_sessile(results_by_name):
    """Contact angle of the circular cap with the drop's area (2 sum(phi) dx^2 of the half) and height (phi = 1/2 on the
    symmetry axis column, from the wall face y = 0) against contact_angle."""
    results = results_by_name[_RUN]
    phase, x, y = _field(results, 'phase')
    area = 2.0 * float(np.sum(phase)) * _CELL ** 2
    axis_column = phase[0, :]
    if not (axis_column[0] > 0.5 > axis_column[-1]):
        return {'measured': math.nan, 'expected': _SESSILE_ANGLE, 'error': math.inf, 'tolerance': _SESSILE_TOLERANCE,
                'details': {'axis_column': axis_column.tolist()}}
    height = float(np.interp(0.5, axis_column[::-1], y[::-1]))
    angle = circular_cap_angle(area, height)
    speed, _, _ = _field(results, 'u_abs')
    return {'measured': angle, 'expected': _SESSILE_ANGLE, 'error': abs(angle - _SESSILE_ANGLE) / _SESSILE_ANGLE,
            'tolerance': _SESSILE_TOLERANCE,
            'details': {'height_m': height, 'area_m2': area,
                        'start_half_disc_area_m2': 0.5 * math.pi * (_SESSILE_RADIUS * _CELL) ** 2,
                        'base_half_width_first_row_m': float(np.interp(0.5, phase[:, 0][::-1], x[::-1])),
                        'peak_spurious_speed_m_per_s': float(np.max(speed)), 'start_angle_deg': 90.0}}


_SETUP = (f'laminar_flow with multiphase \'phase_field\' (interface_width {_WIDTH:g} cells) on {_CELL * 1e3:g} mm '
          f'cells, the material ({_VISCOSITY:g} Pa s, {_DENSITY:g} kg/m^3) = phase 1')
PHASE_CASES = (
    SelfTestCase(
        name='fluid_laplace_drop', label='Laminar flow: Laplace pressure of a 2D drop (phase field)',
        description=(f'{_SETUP}, in a periodic {_LAPLACE_CELLS} x {_LAPLACE_CELLS} square, both fluids matched, a drop '
                     f'of radius {_LAPLACE_RADIUS:g} cells started on the tanh profile, surface tension '
                     f'{_LAPLACE_SIGMA:.4g} N/m (0.01 in lattice units), {_LAPLACE_STEPS} transient lattice steps. '
                     'Exact (Young-Laplace, 2D): p_in - p_out = sigma / R; measured = mean pressure where phi > 0.99 '
                     'minus where phi < 0.01, R from the phase area sqrt(sum(phi) dx^2 / pi). error = max(|jump / '
                     '(sigma / R) - 1|, the relative change of sum(phi) scaled so that '
                     f'{_MASS_TOLERANCE:g} meets the tolerance); tolerance {_LAPLACE_TOLERANCE:g}. The '
                     'spurious-current peak is in the details.'),
        specs=_laplace_specs, check=_check_laplace),
    SelfTestCase(
        name='fluid_two_layer_couette', label='Laminar flow: two-layer Couette flow (phase field, viscosity contrast)',
        description=(f'{_SETUP}, below y = H/2 of a {_LAYER_CELLS[0]} x {_LAYER_CELLS[1]} box, the second fluid '
                     f'({_LAYER_RATIO:g} x as viscous, same density) above, a flat tanh interface, no surface tension, '
                     f'periodic x, y_lo fixed, y_hi sliding at {_LAYER_VELOCITY:.4g} m/s, {_LAYER_STEPS} transient '
                     'lattice steps from rest. Exact: uniform shear stress, u(y) = U int_0^y dy / mu / int_0^H dy / mu '
                     'with mu(y) of the tanh profile (quadrature). error = max(|u_x - u_ref| / U, |u_y| / U, the '
                     f'scaled relative change of sum(phi)); tolerance {_LAYER_TOLERANCE:g}.'),
        specs=_layer_specs, check=_check_layer),
    SelfTestCase(
        name='fluid_hydrostatic_column', label='Laminar flow: hydrostatic water column under air (phase field)',
        description=(f'{_SETUP}, in a {_HYDRO_CELLS[0]} x {_HYDRO_CELLS[1]} box (periodic x, walls on y): water below '
                     f'y = {_HYDRO_LEVEL:g} cells, a second fluid of density ratio {_HYDRO_RATIO:g} above (same '
                     f'kinematic viscosity), gravity {_HYDRO_G:.4g} m/s^2 along -y (1e-4 lattice), no surface '
                     f'tension, {_HYDRO_STEPS} lattice steps from zero pressure. Exact: dp/dy = -rho(phi) g with rho = '
                     'phi rho1 + (1 - phi) rho2 of the measured column phase (trapezoid quadrature), both profiles '
                     'relative to their means. Tests the velocity-based density-ratio forcing and the published '
                     'pressure p* c_s^2 rho(phi). error = max(|p - p_ref| / (rho1 g h), max |u| / sqrt(g h)); '
                     f'tolerance {_HYDRO_TOLERANCE:g}.'),
        specs=_hydrostatic_specs, check=_check_hydrostatic),
    SelfTestCase(
        name='fluid_standing_wave', label='Laminar flow: standing gravity wave under air (phase field, dispersion)',
        description=(f'{_SETUP}, in a {_WAVE_CELLS[0]} x {_WAVE_CELLS[1]} tank: periodic x (one wavelength), slip '
                     f'bottom and lid, water {_WAVE_DEPTH:g} cells deep under air (density ratio {_WAVE_RATIO:g}, '
                     f'same kinematic viscosity, relaxation_time {_WAVE_TAU:g}), gravity {_WAVE_G:.4g} m/s^2 along -y, '
                     f'no surface tension; the surface starts at rest as h + a cos(k x) (a = {_WAVE_AMPLITUDE:g} '
                     f'cells) with its hydrostatic pressure; {_WAVE_STEPS} lattice steps (~5 periods). Exact (linear, '
                     'inviscid): omega^2 = g k (rho1 - rho2) / (rho1 coth(k h1) + rho2 coth(k h2)). measured = the '
                     'angular frequency of the bottom pressure under the crest (least-squares damped sinusoid, decay '
                     '2 nu k^2). error = max(|omega / omega_ref - 1|, the scaled relative change of sum(phi)); '
                     f'tolerance {_WAVE_TOLERANCE:g}.'),
        specs=_wave_specs, check=_check_wave),
    SelfTestCase(
        name='fluid_sessile_drop', label='Laminar flow: sessile drop contact angle (phase field)',
        description=(f'{_SETUP}: a half drop (symmetry slip face x_lo) on the wall y_lo of a {_SESSILE_CELLS[0]} x '
                     f'{_SESSILE_CELLS[1]} box (slip x_hi, y_hi), started as a half disc of radius '
                     f'{_SESSILE_RADIUS:g} cells (90 degrees), contact_angle {_SESSILE_ANGLE:g} degrees, surface '
                     f'tension {_SESSILE_SIGMA:.4g} N/m (0.01 lattice), density ratio {_SESSILE_RATIO:g}, no gravity, '
                     f'{_SESSILE_STEPS} lattice steps. Exact: a circular cap of the same area, theta from its height h '
                     'and area A (A = R^2 (theta - sin theta cos theta), h = R (1 - cos theta), bisection); measured = '
                     'that angle with A = 2 sum(phi) dx^2 and h the phi = 1/2 point of the column on the symmetry '
                     f'axis. error = |theta / theta_ref - 1|; tolerance {_SESSILE_TOLERANCE:g} (~5 degrees).'),
        specs=_sessile_specs, check=_check_sessile),
)


def _phase_parity_case(name, label, wrapped_cases, max_wall_time):
    """backend_parity_case of phase-field cases (the numpy twins of the phase kernels and lbm_phase_step on the cpu)."""
    case = backend_parity_case(name, label, wrapped_cases, max_wall_time=max_wall_time)
    names = ', '.join(wrapped.name for wrapped in wrapped_cases)
    return dataclasses.replace(case, description=(
        f'The laminar_flow phase-field cases {names} on solver_defaults.backend cpu (numpy twins of the phase '
        'extension, derivatives and advance and of the two-fluid lattice step with its face rules) and gpu: each '
        f"case's check grades the cpu runs and its measured value must match the gpu run within a relative "
        f'{PARITY_TOLERANCE:g}. Without a usable GPU only the cpu checks count.'))


# run only inside fluid_phase_cpu_gpu (both backends), not as cases of their own
_PARITY_NAMES = ('fluid_two_layer_couette', 'fluid_hydrostatic_column')
PHASE_SELFTEST_CASES = (
    *(case for case in PHASE_CASES if case.name not in _PARITY_NAMES),
    _phase_parity_case('fluid_phase_cpu_gpu', 'Laminar flow: two fluids, CPU backend vs GPU',
                       cases_named(PHASE_CASES, *_PARITY_NAMES), max_wall_time=1800.0),
)
