"""Self-test of the couplings of electromigration (definitions_migration.py registers it): a closed line with the field
of electric_currents and the temperature of heat (steady, triangles), and with the field of electric_currents and the
start stress of a clamped, cooled solid (time-dependent with steps far longer than the relaxation, tetrahedra). The
material constants are made up for the test, no data."""
import math

from ..core.constants import ELEMENTARY_CHARGE, K_B, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, float32_value, with_exact_cg
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                          StudySpec)

_MIGRATION, _CURRENTS, _HEAT, _SOLID = 'migration', 'currents', 'heat', 'solid'
_RUNS = {'heated': 'x', 'stressed': 'z'}     # run -> axis of the line (z: tetrahedra)
_LENGTH, _CELL = 2e-5, 2e-6                  # m
_VOLTAGE = 8e-3                              # V: 400 V/m
_COLD, _HOT, _START = 550.0, 600.0, 3e7      # K, K, Pa (run heated)
_COOLING = -100.0                            # K (run stressed)
_METAL = {'atom_diffusivity': 1e-8, 'atom_diffusion_energy': 0.9, 'atomic_volume': 1.2e-29, 'migration_modulus': 2.8e10,
          'effective_charge_number': 1.0, 'heat_of_transport': 0.1, 'sigma_dc': 2.5e7, 'k': 200.0,
          'youngs_modulus': 1e11, 'poisson_ratio': 0.3, 'alpha': 1.5e-5}
_STEPS, _LONG = 3, 1000.0                    # steps of _LONG x L^2 / kappa
# heated: 1 / T and D(T) per element, second order in the temperature step of a cell (5 K); stressed: linear in space,
# float32 fields. Estimated 1e-4 and 1e-6, not calibrated
_TOLERANCES = {'heated': 1e-3, 'stressed': 1e-5}


def _constant(name) -> float:
    return float32_value(_METAL[name])


def _relaxation_time() -> float:
    """L^2 / kappa [s] at _COLD, kappa = D B Omega / (k T)."""
    thermal = K_B * _COLD
    return _LENGTH ** 2 * thermal / (_METAL['atom_diffusivity'] * math.exp(
        -_METAL['atom_diffusion_energy'] * ELEMENTARY_CHARGE / thermal) * _METAL['migration_modulus']
        * _METAL['atomic_volume'])


def _spec(run):
    axis = _RUNS[run]
    axes = 'xyz' if axis == 'z' else 'xy'
    settings = {'current_source': 'coupled'}
    physics = [PhysicsSpec(_CURRENTS, 'electric_currents', settings={'discretization': 'linear'}, features=[
        FeatureSpec('high', 'voltage', [f'{axis}_lo'], {'voltage': _VOLTAGE}),
        FeatureSpec('low', 'voltage', [f'{axis}_hi'], {'voltage': 0.0})])]
    couplings = [CouplingSpec('wind', 'currents_migration_wind', _CURRENTS, _MIGRATION)]
    if run == 'heated':
        settings.update(temperature_source='coupled', initial_stress=_START)
        physics.append(PhysicsSpec(_HEAT, 'heat', settings={'T0': _COLD, 'discretization': 'linear'}, features=[
            FeatureSpec('cold', 'temperature', [f'{axis}_lo'], {'temperature': _COLD}),
            FeatureSpec('hot', 'temperature', [f'{axis}_hi'], {'temperature': _HOT})]))
        couplings.append(CouplingSpec('warmth', 'heat_migration_temperature', _HEAT, _MIGRATION))
        study = StudySpec(type=STATIONARY_STUDY)
    else:
        step = _LONG * _relaxation_time()
        settings.update(temperature=_COLD, initial_stress_source='coupled', time_step=step)
        physics.append(PhysicsSpec(_SOLID, 'solid_mechanics_3d', settings={'discretization': 'linear'}, features=[
            FeatureSpec('clamp', 'roller', [f'{other}_{side}' for other in axes for side in ('lo', 'hi')]),
            FeatureSpec('cool', 'temperature_change', ['all'], {'delta_T': _COOLING})]))
        couplings.append(CouplingSpec('start', 'solid_migration_stress', _SOLID, _MIGRATION))
        study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _STEPS * step})
    physics.append(PhysicsSpec(_MIGRATION, 'electromigration', settings=settings,
                               features=[FeatureSpec('metal', 'metal_stress', ['all'])]))
    return with_exact_cg(ModelSpec(
        title=f'Self-test: electromigration couplings ({run})',
        domain=DomainSpec(**{f'size_{other}': _LENGTH if other == axis else _CELL for other in axes}),
        materials=[MaterialSpec('metal', properties=dict(_METAL), selection=['all'])], physics=physics,
        couplings=couplings,
        meshes=[MeshSpec(name='mesh', kind=TETRAHEDRON_MESH if axis == 'z' else TRIANGLE_MESH, mode='uniform',
                         dx=_CELL, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=study), [entry.name for entry in physics if entry.name != _SOLID])


def _check(results_by_name):
    """sigma(x) = sigma_0 + e Z* E (x - L / 2) / Omega + Q* (ln T(x) - mean ln T) / Omega, E = V / L, T linear in x;
    stressed: T uniform, sigma_0 = -E_Y alpha dT / (1 - 2 nu) of the clamped solid."""
    checks = SubChecks()
    volume = _constant('atomic_volume')
    wind = 0.5 * ELEMENTARY_CHARGE * _constant('effective_charge_number') * _VOLTAGE / volume
    thermal = ELEMENTARY_CHARGE * _constant('heat_of_transport') / volume
    mean_log = (_HOT * math.log(_HOT) - _COLD * math.log(_COLD)) / (_HOT - _COLD) - 1.0
    clamped = -_constant('youngs_modulus') * _constant('alpha') * _COOLING / (1.0 - 2.0 * _constant('poisson_ratio'))
    expected = {'heated': (_START, wind + thermal * (math.log(_HOT) - mean_log),
                           -wind + thermal * (math.log(_COLD) - mean_log)),
                'stressed': (clamped, wind, -wind)}
    for run, (start, high, low) in expected.items():
        result = results_by_name[run].result(_MIGRATION, 'metal')
        for name, column, value in (('mean', 'mean', start), ('cathode_end', 'values', start + high),
                                    ('anode_end', 'smallest', start + low)):
            checks.add_error(f'{run}_{name}', abs(float(result[column][-1]) - value) / (high - low), _TOLERANCES[run],
                             value=float(result[column][-1]), expected=value)
    return checks.result(wind=wind, thermal=thermal * math.log(_HOT / _COLD))


MIGRATION_COUPLING_CASES = (
    SelfTestCase(
        name='migration_coupled_line', label='Electromigration: current, temperature and start stress coupled',
        description=('electromigration of a closed line: steady with the field of electric_currents and the '
                     'temperature gradient of heat (triangles), and after long time steps with the field of '
                     'electric_currents and the start stress of a clamped, cooled solid (tetrahedra). Stress of '
                     'both ends and mean against the closed form (electron wind e Z* E x / Omega, thermomigration Q* '
                     'ln T / Omega, atoms kept); '
                     f"tolerances {_TOLERANCES['heated']:g} and {_TOLERANCES['stressed']:g} of the difference between "
                     'the ends (not calibrated).'),
        specs=lambda: {run: _spec(run) for run in _RUNS}, check=_check),
)
