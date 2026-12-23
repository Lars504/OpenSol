"""Self-tests of moisture_transport against closed forms: water uptake of a plate (Fourier series), steady permeation of
two layers of different solubility (planar, axisymmetric, tetrahedra), a sealed two-layer body heated through climate
steps (its water stays) and a plate that comes to equilibrium with each climate step. The material constants are made up
for the tests, no data. The couplings are tested in coupling/selftests_moisture.py."""
import math

import numpy as np

from ...core.constants import GAS_CONSTANT, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, with_exact_cg
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)

_MOISTURE = 'moisture'
_TYPE = 'moisture_transport'   # = definition.TYPE_NAME (not imported)
# saturation pressures stated for the Wagner-Pruss equation: triple point and normal boiling point (ITS-90)
_SATURATION_POINTS = ((273.16, 611.657), (373.1243, 101325.0))   # K, Pa
_SATURATION_TOLERANCE = 1e-6


def _spec(run, axes, size, cell, settings, features, materials, study, geometry=(), derived=()):
    mesh = MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if len(axes) == 3 else TRIANGLE_MESH, mode='uniform', dx=cell,
                    mesher='builtin')
    return with_exact_cg(ModelSpec(
        title=f'Self-test: moisture ({run})', domain=DomainSpec(**{f'size_{axis}': size[axis] for axis in axes}),
        geometry=list(geometry), materials=list(materials),
        physics=[PhysicsSpec(_MOISTURE, _TYPE, settings=settings, features=list(features))], meshes=[mesh],
        derived_values=list(derived), solver_defaults=cpu_defaults(), study=study), (_MOISTURE,))


def _series(results, feature) -> tuple:
    series = results.result(_MOISTURE, feature)
    return np.asarray(series['t'], dtype=np.float64), np.asarray(series['values'], dtype=np.float64)


def _law(prefactor, energy, temperature) -> float:
    """prefactor exp(energy / (R T)) of the float32 material constants."""
    return float32_value(prefactor) * math.exp(float32_value(energy) / (GAS_CONSTANT * temperature))


# ---- moisture_plate_uptake: a dry plate, both faces at once in a humid climate, constant D and S ----
_PLATE_LENGTH, _PLATE_CELL = 1e-3, 2.5e-5             # m
_PLATE_HEIGHT = 2.0 * _PLATE_CELL
_PLATE_D, _PLATE_S = 1e-12, 2e-3                      # m^2/s, kg/(m^3 Pa)
_PLATE_T, _PLATE_HUMIDITY = 300.0, 0.85               # K, 1
_PLATE_STEP, _PLATE_STEPS = 1000.0, 200               # s: D t / L^2 = 0.2 at the end
_PLATE_FIRST = 20                                     # first compared step (backward Euler smears the start)
_PLATE_TOLERANCE = 5e-3                               # of the saturated value; estimated 2e-3, not calibrated


def _plate_spec():
    size = {'x': _PLATE_LENGTH, 'y': _PLATE_HEIGHT}
    features = [FeatureSpec('air', 'ambient_humidity', ['x_lo', 'x_hi'], {'relative_humidity': _PLATE_HUMIDITY}),
                FeatureSpec('water', 'moisture_content', ['all'], {'quantity': 'mass'}),
                FeatureSpec('middle', 'moisture_probe', ['centre'], {'quantity': 'relative_humidity'})]
    return _spec('plate uptake', 'xy', size, _PLATE_CELL, {'temperature': _PLATE_T, 'time_step': _PLATE_STEP}, features,
                 [MaterialSpec('polymer', selection=['all'], properties={'moisture_diffusivity': _PLATE_D,
                                                                          'moisture_solubility': _PLATE_S})],
                 StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _PLATE_STEP * _PLATE_STEPS}),
                 geometry=[GeometrySpec('centre', 'point', {'x': 0.5 * _PLATE_LENGTH, 'y': _PLATE_CELL})])


def _check_plate(results_by_name):
    """Uptake M / M_sat = 1 - sum 8 / ((2n+1)^2 pi^2) e_n, middle RH / RH_air = 1 - sum 4 (-1)^n / ((2n+1) pi) e_n,
    e_n = exp(-(2n+1)^2 pi^2 D t / L^2)."""
    from .laws import saturation_pressure
    checks = SubChecks()
    for temperature, expected in _SATURATION_POINTS:
        checks.add_relative(f'saturation_{temperature:g}K', saturation_pressure(temperature), expected,
                            _SATURATION_TOLERANCE)
    results = results_by_name['plate']
    saturated = (float32_value(_PLATE_S) * _PLATE_HUMIDITY * saturation_pressure(_PLATE_T) * _PLATE_LENGTH
                 * _PLATE_HEIGHT)
    odd = 2.0 * np.arange(200) + 1.0
    signs = (-1.0) ** np.arange(200)
    for feature, scale, weights in (('water', saturated, 8.0 / (odd * math.pi) ** 2),
                                    ('middle', _PLATE_HUMIDITY, 4.0 * signs / (odd * math.pi))):
        times, values = _series(results, feature)
        checks.add(f'{feature}_samples', len(times) == _PLATE_STEPS + 1, value=len(times))
        times, values = times[_PLATE_FIRST:], values[_PLATE_FIRST:] / scale
        decay = np.exp(-np.outer(times, (odd * math.pi) ** 2) * float32_value(_PLATE_D) / _PLATE_LENGTH ** 2)
        checks.add_error(feature, float(np.max(np.abs(values - (1.0 - decay @ weights)))), _PLATE_TOLERANCE,
                         final=float(values[-1]))
    return checks.result()


# ---- moisture_layered_permeation: two layers between a wet and a dry climate, steady ----
# layer: thickness [m], D_0 [m^2/s], E_D [J/mol], S_0 [kg/(m^3 Pa)], E_S [J/mol]
_LAYERS = {'lower': (2e-4, 1e-5, 40000.0, 1.6e-9, 35000.0), 'upper': (1e-4, 2e-5, 40000.0, 1e-6, 20000.0)}
_LAYER_CELL, _LAYER_WIDTH = 5e-5, 1e-4                # m; width: each other side (axisymmetric: the radius)
_LAYER_T = 358.15                                     # K
_WET, _DRY = 0.85, 0.1                                # relative humidity at the lower / upper face
_LAYER_TRANSFER = 2e-12                               # kg/(m^2 s Pa), run tetrahedra: on the wet face
_LAYER_RUNS = {'triangles': ('x', 'planar'), 'axisymmetric': ('y', 'axisymmetric'), 'tetrahedra': ('z', '3d')}
_LAYER_TOLERANCE = 1e-6                               # linear per layer: float32 material constants, solver tolerance


def _layer_materials():
    names = ('moisture_diffusivity', 'moisture_diffusion_energy', 'moisture_solubility', 'moisture_solution_energy')
    return [MaterialSpec(f'{name}_polymer', properties=dict(zip(names, values[1:])), selection=[name])
            for name, values in _LAYERS.items()]


def _stack(axis, axes):
    """(size per axis, GeometrySpecs of the two layers and a point in the middle of each)."""
    size = {other: _LAYER_WIDTH for other in axes}
    size[axis] = sum(values[0] for values in _LAYERS.values())
    geometry, low = [], 0.0
    for name, (thickness, *_) in _LAYERS.items():
        high = low + thickness
        box = {}
        for other in axes:
            box[f'{other}0'], box[f'{other}1'] = (low, high) if other == axis else (0.0, size[other])
        geometry.append(GeometrySpec(name, 'box' if len(axes) == 3 else 'rectangle', box))
        geometry.append(GeometrySpec(f'{name}_middle', 'point', {
            other: 0.5 * (low + high) if other == axis else _LAYER_CELL for other in axes}))
        low = high
    return size, geometry


def _permeation_spec(run):
    axis, kind = _LAYER_RUNS[run]
    axes = 'xyz' if kind == '3d' else 'xy'
    size, geometry = _stack(axis, axes)
    wet = {'relative_humidity': _WET, **({'transfer_coefficient': _LAYER_TRANSFER} if kind == '3d' else {})}
    features = [FeatureSpec('wet', 'ambient_humidity', [f'{axis}_lo'], wet),
                FeatureSpec('dry', 'ambient_humidity', [f'{axis}_hi'], {'relative_humidity': _DRY}),
                FeatureSpec('wet_face', 'interface_moisture', [f'{axis}_lo'], {'quantity': 'vapour_pressure'}),
                *(FeatureSpec(f'{name}_water', 'moisture_probe', [f'{name}_middle'],
                              {'quantity': 'water_concentration'}) for name in _LAYERS)]
    settings = {'temperature': _LAYER_T, **({'geometry': kind} if kind == 'axisymmetric' else {})}
    return _spec(f'layered permeation, {run}', axes, size, _LAYER_CELL, settings, features, _layer_materials(),
                 StudySpec(type=STATIONARY_STUDY), geometry,
                 [DerivedValueSpec(f'{name}_flow', f'{_MOISTURE}_{name}_inflow', [], 'expression')
                  for name in ('wet', 'dry')])


def _check_permeation(results_by_name):
    """Series resistances d / (D S) (+ 1 / h): J = (p_wet - p_dry) / sum; p is linear per layer, C = S p jumps."""
    from .laws import saturation_pressure
    checks = SubChecks()
    wet, dry = (humidity * saturation_pressure(_LAYER_T) for humidity in (_WET, _DRY))
    solubility = {name: _law(values[3], values[4], _LAYER_T) for name, values in _LAYERS.items()}
    resistance = {name: values[0] / (_law(values[1], -values[2], _LAYER_T) * solubility[name])
                  for name, values in _LAYERS.items()}
    for run, (_, kind) in _LAYER_RUNS.items():
        results = results_by_name[run]
        surface = 1.0 / _LAYER_TRANSFER if kind == '3d' else 0.0
        flux = (wet - dry) / (surface + sum(resistance.values()))
        area = {'planar': _LAYER_WIDTH, 'axisymmetric': math.pi * _LAYER_WIDTH ** 2, '3d': _LAYER_WIDTH ** 2}[kind]
        derived = results.summary()['derived']
        checks.add_relative(f'{run}_inflow', float(derived['wet_flow']), flux * area, _LAYER_TOLERANCE)
        checks.add_relative(f'{run}_outflow', float(derived['dry_flow']), -flux * area, _LAYER_TOLERANCE)
        pressure = wet - flux * surface
        checks.add_relative(f'{run}_wet_face', _series(results, 'wet_face')[1][-1], pressure, _LAYER_TOLERANCE)
        for name in _LAYERS:
            middle = pressure - 0.5 * flux * resistance[name]
            checks.add_relative(f'{run}_{name}_water', _series(results, f'{name}_water')[1][-1],
                                solubility[name] * middle, _LAYER_TOLERANCE)
            pressure -= flux * resistance[name]
    return checks.result()


# ---- moisture_sealed_heating: the two layers sealed, ramped from 300 K to 500 K and held ----
_SEALED_ROWS = [[600.0, 300.0, 0.0], [600.0, 500.0, 0.0], [1200.0, 500.0, 0.0]]   # s, K, relative humidity (unused)
_SEALED_HUMIDITY = 0.5
_SEALED_DURATION = sum(row[0] for row in _SEALED_ROWS)   # s, one runner step: the physics cuts it itself
_SEALED_STEPS = 10                    # per row: the hold leaves < 1e-6 of the slowest profile
_CONSERVED_TOLERANCE = 1e-9           # round-off and the residual of the exact_cg node
_SEALED_TOLERANCE = 1e-5
_SEALED_MOVED = 0.2                   # least share of the water that must change layer (else the test shows little)


def _sealed_spec():
    size, geometry = _stack('x', 'xy')
    features = [FeatureSpec('water', 'moisture_content', ['all'], {'quantity': 'mass'}),
                *(FeatureSpec(f'{name}_water', 'moisture_content', [name], {'quantity': 'mass'}) for name in _LAYERS)]
    settings = {'temperature_source': 'steps', 'temperature': _SEALED_ROWS[0][1], 'climate_steps': _SEALED_ROWS,
                'step_transition': 'ramp', 'steps_per_row': _SEALED_STEPS, 'time_step': _SEALED_DURATION,
                'initial_humidity': _SEALED_HUMIDITY}
    return _spec('sealed body, heated', 'xy', size, _LAYER_CELL, settings, features, _layer_materials(),
                 StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _SEALED_DURATION}),
                 geometry)


def _check_sealed(results_by_name):
    """Start: M_i = S_i(T0) p0 V_i. The sum stays; at the end p is uniform, so layer i holds the share S_i V_i / sum of
    the final temperature."""
    from .laws import saturation_pressure
    checks = SubChecks()
    results = results_by_name['sealed']
    start, end = _SEALED_ROWS[0][1], _SEALED_ROWS[-1][1]
    capacity = {name: [_law(values[3], values[4], temperature) * values[0] * _LAYER_WIDTH
                       for temperature in (start, end)] for name, values in _LAYERS.items()}
    first, last = (sum(values[index] for values in capacity.values()) for index in (0, 1))
    _, total = _series(results, 'water')
    checks.add_relative('start', total[0], first * _SEALED_HUMIDITY * saturation_pressure(start), _SEALED_TOLERANCE)
    checks.add_error('conserved', float(np.max(np.abs(total / total[0] - 1.0))), _CONSERVED_TOLERANCE)
    for name in _LAYERS:
        _, values = _series(results, f'{name}_water')
        checks.add_relative(f'{name}_share', values[-1] / total[-1], capacity[name][1] / last, _SEALED_TOLERANCE)
    moved = capacity['upper'][1] / last - capacity['upper'][0] / first
    checks.add_bound('moved', moved, _SEALED_MOVED, at_least=True)
    return checks.result()


# ---- moisture_climate_steps: a thin plate that reaches equilibrium in every step ----
_CLIMATE_ROWS = [[3.6e5, 303.15, 0.6], [3000.0, 500.0, 0.05]]   # s, K, relative humidity
_CLIMATE_DURATION = sum(row[0] for row in _CLIMATE_ROWS)          # s, one runner step
_CLIMATE_CELL, _CLIMATE_LENGTH = 2.5e-5, 1e-4                   # m
_CLIMATE_STEPS = 20
_CLIMATE_TOLERANCE = 1e-5


def _climate_spec():
    names = ('moisture_diffusivity', 'moisture_diffusion_energy', 'moisture_solubility', 'moisture_solution_energy')
    features = [FeatureSpec('air', 'ambient_humidity', ['x_lo', 'x_hi'], {'climate': 'steps'}),
                FeatureSpec('water', 'moisture_content', ['all'], {'quantity': 'mean_concentration'})]
    settings = {'temperature_source': 'steps', 'temperature': _CLIMATE_ROWS[0][1], 'climate_steps': _CLIMATE_ROWS,
                'steps_per_row': _CLIMATE_STEPS, 'time_step': _CLIMATE_DURATION}
    return _spec('climate steps', 'xy', {'x': _CLIMATE_LENGTH, 'y': _CLIMATE_CELL}, _CLIMATE_CELL, settings, features,
                 [MaterialSpec('polymer', properties=dict(zip(names, _LAYERS['lower'][1:])), selection=['all'])],
                 StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _CLIMATE_DURATION}))


def _check_climate(results_by_name):
    """C = S(T) RH p_sat(T) at the end of each step; one sample per part of a step."""
    from .laws import saturation_pressure
    checks = SubChecks()
    times, values = _series(results_by_name['steps'], 'water')
    checks.add('samples', len(times) == 1 + _CLIMATE_STEPS * len(_CLIMATE_ROWS), value=len(times))
    end = 0.0
    for number, (duration, temperature, humidity) in enumerate(_CLIMATE_ROWS, start=1):
        end += duration
        found = int(np.argmin(np.abs(times - end)))
        checks.add_error(f'time_{number}', abs(times[found] / end - 1.0), 1e-9)
        checks.add_relative(f'step_{number}', values[found],
                            _law(*_LAYERS['lower'][3:], temperature) * humidity * saturation_pressure(temperature),
                            _CLIMATE_TOLERANCE)
    return checks.result()


MOISTURE_CASES = (
    SelfTestCase(
        name='moisture_plate_uptake', label='Moisture: water uptake of a plate',
        description=(f'moisture_transport (triangles) of a dry plate with both faces at {_PLATE_HUMIDITY:g} relative '
                     'humidity: total water and humidity in the middle over time against the Fourier series of Fick '
                     f'diffusion, to {_PLATE_TOLERANCE:g} of saturation (first order in time, not calibrated); '
                     'saturation pressure of water at the triple and the boiling point.'),
        specs=lambda: {'plate': _plate_spec()}, check=_check_plate),
    SelfTestCase(
        name='moisture_layered_permeation', label='Moisture: permeation of two layers',
        description=('Steady moisture_transport through two layers of different diffusivity and solubility (triangles '
                     'planar and axisymmetric; tetrahedra with a surface transfer coefficient): the flow of the '
                     'series resistances d / (D S) and the water per volume S p in each layer, which jumps at the '
                     f'interface. Linear per layer, so exact; tolerance {_LAYER_TOLERANCE:g} (float32 constants, not '
                     'calibrated).'),
        specs=lambda: {run: _permeation_spec(run) for run in _LAYER_RUNS}, check=_check_permeation),
    SelfTestCase(
        name='moisture_sealed_heating', label='Moisture: sealed body while heating',
        description=('moisture_transport of two sealed layers whose solubilities fall differently with temperature, '
                     'ramped from 300 K to 500 K by climate steps: the total water stays to '
                     f'{_CONSERVED_TOLERANCE:g}, and at the end each layer holds its share S V of it.'),
        specs=lambda: {'sealed': _sealed_spec()}, check=_check_sealed),
    SelfTestCase(
        name='moisture_climate_steps', label='Moisture: equilibrium with climate steps',
        description=('moisture_transport of a thin plate through two long climate steps (damp storage, hot and dry): '
                     'the water per volume S(T) RH p_sat(T) at the end of each, and the number of time steps.'),
        specs=lambda: {'steps': _climate_spec()}, check=_check_climate),
)
