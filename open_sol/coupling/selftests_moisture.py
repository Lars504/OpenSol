"""Self-test of the couplings of moisture_transport (definitions_moisture.py registers it): a block free to expand that
takes up water and warms up. Its strain is beta C + alpha dT in every direction without any stress, in the linear and
the nonlinear solids, axisymmetric with the temperature given and on tetrahedra with the temperature of a heat physics.
The material constants are made up for the test, no data."""
import math

from ..core.constants import GAS_CONSTANT, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, float32_value, last_value, with_exact_cg
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, StudySpec)

_MOISTURE, _SOLID, _HEAT = 'moisture', 'solid', 'heat'
_RUNS = {   # run -> (solid type, 3D); the coupling and type names are literals: selftests import no definitions
    'linear': ('solid_mechanics', False), 'nonlinear': ('nonlinear_solid', False),
    'linear_3d': ('solid_mechanics_3d', True), 'nonlinear_3d': ('nonlinear_solid_3d', True)}
_CELL = 0.5e-3                               # m
_SIZE = {'x': 1e-3, 'y': 2e-3, 'z': 1e-3}    # m
_POINT = {'x': 0.5e-3, 'y': 1.5e-3, 'z': 0.5e-3}
_T0, _T = 293.15, 353.15                     # K: stress-free (the default of heat and the solids), of the climate
_HUMIDITY = 0.6
_MATERIAL = {'youngs_modulus': 1e10, 'poisson_ratio': 0.3, 'alpha': 1.5e-5,
             'moisture_diffusivity': 1e-5, 'moisture_diffusion_energy': 40000.0, 'moisture_solubility': 2e-7,
             'moisture_solution_energy': 20000.0, 'moisture_swelling': 2e-4}
_TOLERANCE = 1e-5                            # float32 material constants, coupled values and outputs


def _spec(run):
    solid_type, three_d = _RUNS[run]
    axes = 'xyz' if three_d else 'xy'
    geometry = {} if three_d else {'geometry': 'axisymmetric'}
    solid = PhysicsSpec(_SOLID, solid_type, settings={
        'discretization': 'linear', **geometry,
        **({'tolerance': 1e-11, 'max_iterations': 30} if solid_type.startswith('nonlinear') else {})}, features=[
            FeatureSpec('base', 'roller', [f'{axis}_lo' for axis in axes] if three_d else ['y_lo']),
            *(FeatureSpec(f'u_{axis}_p', 'solid_probe', ['p'], {'component': f'u_{axis}'}) for axis in axes),
            FeatureSpec('stress', 'solid_probe', ['p'], {'component': 'von_mises'})])
    moisture = PhysicsSpec(_MOISTURE, 'moisture_transport', settings={
        'temperature': _T0 if three_d else _T, 'temperature_source': 'coupled' if three_d else 'uniform', **geometry},
        features=[FeatureSpec('air', 'ambient_humidity', ['x_hi', 'y_hi'],
                              {'relative_humidity': _HUMIDITY, 'ambient_temperature': _T})])
    physics, couplings = [moisture, solid], [CouplingSpec('swelling', 'moisture_solid_swelling', _MOISTURE, _SOLID)]
    if three_d:
        physics.insert(0, PhysicsSpec(_HEAT, 'heat', settings={'T0': _T0, 'discretization': 'linear'}, features=[
            FeatureSpec('held', 'temperature', ['y_lo', 'y_hi'], {'temperature': _T})]))
        couplings += [CouplingSpec('warming', 'heat_moisture_temperature', _HEAT, _MOISTURE),
                      CouplingSpec('expansion', 'heat_solid_thermal_strain', _HEAT, _SOLID)]
    else:
        solid.features.append(FeatureSpec('warm', 'temperature_change', ['all'], {'delta_T': _T - _T0}))
    return with_exact_cg(ModelSpec(
        title=f'Self-test: free swelling ({run})', domain=DomainSpec(**{f'size_{axis}': _SIZE[axis] for axis in axes}),
        geometry=[GeometrySpec('p', 'point', {axis: _POINT[axis] for axis in axes})],
        materials=[MaterialSpec('polymer', properties={**_MATERIAL, **({'k': 0.5} if three_d else {})},
                                selection=['all'])], physics=physics,
        couplings=couplings,
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if three_d else TRIANGLE_MESH, mode='uniform', dx=_CELL,
                         mesher='builtin')],
        solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY)),
        (_MOISTURE, _HEAT) if three_d else (_MOISTURE,))


def _check(results_by_name):
    """u_i = (beta C + alpha dT) x_i with C = S(T) RH p_sat(T), stress 0 (scale E x strain)."""
    from ..physics.moisture.laws import saturation_pressure
    checks = SubChecks()
    constants = {name: float32_value(value) for name, value in _MATERIAL.items()}
    concentration = (constants['moisture_solubility']
                     * math.exp(constants['moisture_solution_energy'] / (GAS_CONSTANT * _T))
                     * _HUMIDITY * saturation_pressure(_T))
    swelling, thermal = constants['moisture_swelling'] * concentration, constants['alpha'] * (_T - _T0)
    strain = swelling + thermal
    for run, (_, three_d) in _RUNS.items():
        results = results_by_name[run]
        for axis in 'xyz' if three_d else 'xy':
            checks.add_relative(f'{run}_u_{axis}', last_value(results, _SOLID, f'u_{axis}_p'), strain * _POINT[axis],
                                _TOLERANCE)
        checks.add_error(f'{run}_stress', abs(last_value(results, _SOLID, 'stress'))
                         / (constants['youngs_modulus'] * strain), _TOLERANCE)
    return checks.result(swelling_strain=swelling, thermal_strain=thermal)


MOISTURE_COUPLING_CASES = (
    SelfTestCase(
        name='moisture_free_swelling', label='Moisture: free swelling and thermal expansion',
        description=('A block free to expand, in equilibrium with a hot humid climate: displacement (beta C + '
                     'alpha dT) x and no stress in solid_mechanics, nonlinear_solid (axisymmetric triangles, '
                     'temperature given) and their 3D types (tetrahedra, temperature of a heat physics through '
                     'heat_moisture_temperature and heat_solid_thermal_strain). Linear elements are exact; tolerance '
                     f'{_TOLERANCE:g} (float32 storage, not calibrated).'),
        specs=lambda: {run: _spec(run) for run in _RUNS}, check=_check),
)
