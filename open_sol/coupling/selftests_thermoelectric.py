"""Self-tests of the thermoelectric couplings (coupling/definitions_thermoelectric.py: heat_currents_seebeck,
currents_heat_peltier, with currents_heat_joule) on tetrahedra; the triangle paths are the examples
analytic_thermocouple_emf / analytic_peltier_cooler. One p / n couple unfolded into a bar of Kuhn cubes along x (p leg,
copper hot block, n leg), both cold ends and the hot block held: read open-circuit (Seebeck EMF
(S_p - S_n)(T_h - T_c)) and driven by a current I (Peltier heat (S_p - S_n) T_h I at the hot block, -S_p T_c I and
S_n T_c I at the cold ends, cooling powers, drive voltage). The junctions lie on mesh planes and are held, so on any
such mesh J is uniform and the junction totals are exact (per element of P1 T: T_e grad w + w grad T_e = grad(T w)):
only the float32 slots and the stationary loop's change tolerance remain. Driven on quadratic elements too, where T, J
and grad T vary in an element (the T of the legs is a parabola): the same values. Specs built fresh; registered by
definitions_thermoelectric."""
from ..core.constants import TETRAHEDRON_MESH
from ..model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, float32_value
from ..model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                          MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec)

# = definitions_thermoelectric / definitions coupling type names (not imported)
SEEBECK, PELTIER, JOULE = 'heat_currents_seebeck', 'currents_heat_peltier', 'currents_heat_joule'
_HEAT, _CURRENTS = 'heat', 'currents'
_CELL = 2.5e-4                     # m, Kuhn cubes: a 9 x 1 x 1 bar (54 tetrahedra)
_LEG, _BLOCK = 4 * _CELL, _CELL    # m, leg and hot block lengths along x (junctions on cell faces)
_SIDE = _CELL                      # m, square cross-section
_SEEBECK_P, _SEEBECK_N = 2e-4, -2e-4   # V/K (Bi2Te3-like; float32 values in the references)
_SIGMA = {'leg': 1e5, 'block': 5.8e7}  # S/m (float32-exact)
_K = {'leg': 1.5, 'block': 391.0}      # W/(m K) (float32-exact)
_T_COLD, _T_HOT = 290.0, 300.0     # K
_CURRENT = 0.25                    # A, below the maximum-cooling current S_p T_c / R_leg = 0.36 A
_RUNS = {'open': {'drive': 'floating'}, 'driven': {'drive': 'current', 'current': _CURRENT}}
_QUADRATIC = 'driven_quadratic'    # the driven run on quadratic elements
_STUDY_SETTINGS = {'max_iterations': 100, 'tolerance': 1e-6, 'relaxation': 1.0, 'anderson_depth': 3}
_OPEN_TOLERANCE = 1e-5             # open-circuit EMF: J = 0, two sweeps; float32 grad T slot and S
_TOLERANCE = 1e-4                  # driven totals: float32 slots, the loop's 1e-6 change tolerance
_EMF_TOLERANCE = 1e-3              # V - I R: the EMF is ~5 % of the drive voltage
_SCALARS = {'V': f'{_CURRENTS}_voltage_drive', 'Qc_p': f'{_HEAT}_cold_p_heat_flow',
            'Qc_n': f'{_HEAT}_cold_n_heat_flow', 'Q_hot': f'{_HEAT}_hot_heat_flow',
            'Pi_hot': f'{_HEAT}_hot_peltier_heat', 'Pi_cold_p': f'{_HEAT}_cold_p_peltier_heat',
            'Pi_cold_n': f'{_HEAT}_cold_n_peltier_heat'}


def _box(name, x0, x1):
    return GeometrySpec(name, 'box', {'x0': x0, 'y0': 0.0, 'z0': 0.0, 'x1': x1, 'y1': _SIDE, 'z1': _SIDE})


def _couple_spec(drive, order='linear'):
    """The bar with the currents' x_lo terminal `drive` (voltage feature params), x_hi grounded; order: discretization
    of both physics."""
    hot_end = _LEG + _BLOCK
    return ModelSpec(
        title=f"Self-test: thermoelectric couple on tetrahedra ({drive['drive']})",
        domain=DomainSpec(size_x=2 * _LEG + _BLOCK, size_y=_SIDE, size_z=_SIDE),
        geometry=[_box('leg_p', 0.0, _LEG), _box('hot_block', _LEG, hot_end), _box('leg_n', hot_end, hot_end + _LEG)],
        materials=[MaterialSpec('p_type', properties={'sigma_dc': _SIGMA['leg'], 'seebeck': _SEEBECK_P,
                                                      'k': _K['leg']}, selection=['leg_p']),
                   MaterialSpec('copper_block', properties={'sigma_dc': _SIGMA['block'], 'seebeck': 0.0,
                                                            'k': _K['block']}, selection=['hot_block']),
                   MaterialSpec('n_type', properties={'sigma_dc': _SIGMA['leg'], 'seebeck': _SEEBECK_N,
                                                      'k': _K['leg']}, selection=['leg_n'])],
        physics=[PhysicsSpec(_CURRENTS, 'electric_currents', settings={'discretization': order}, features=[
                     FeatureSpec('drive', 'voltage', ['x_lo'], dict(drive)),
                     FeatureSpec('ground', 'voltage', ['x_hi'], {'voltage': 0.0})]),
                 PhysicsSpec(_HEAT, 'heat', settings={'T0': _T_COLD, 'discretization': order}, features=[
                     FeatureSpec('cold_ends', 'temperature', ['x_lo', 'x_hi'], {'temperature': _T_COLD}),
                     FeatureSpec('hot_side', 'temperature', ['hot_block'], {'temperature': _T_HOT}),
                     FeatureSpec('cold_p', 'thermoelectric_junction', ['x_lo']),
                     FeatureSpec('cold_n', 'thermoelectric_junction', ['x_hi']),
                     FeatureSpec('hot', 'thermoelectric_junction', ['hot_block'])])],
        couplings=[CouplingSpec('seebeck', SEEBECK, _HEAT, _CURRENTS),
                   CouplingSpec('peltier', PELTIER, _CURRENTS, _HEAT),
                   CouplingSpec('joule', JOULE, _CURRENTS, _HEAT)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY, settings=dict(_STUDY_SETTINGS)),
        derived_values=[DerivedValueSpec(name, expression, [], GLOBAL_DERIVED_OPERATION)
                        for name, expression in _SCALARS.items()])


def _check_network_refusal(checks):
    """Validation of a thermal network on the driven couple: refused, as the matrix lacks the Peltier heat; accepted
    without that coupling. In its place a field_transfer of T into the heat source: refused, directly or over a second
    heat physics; accepted where the expression drops T or the second physics never sees the first. No run."""
    from ..model.schema import get_registry
    from ..model.validate import validate
    from ..physics.heat.definition_thermal_network import FIELD_TRANSFER, LAGGED_TRANSPORT
    registry = get_registry()
    for coupling_type in LAGGED_TRANSPORT:
        registry.coupling_type(coupling_type)   # raises for a name that is no coupling type
    registry.coupling_type(FIELD_TRANSFER)

    def check(name, refused, couplings, second=False):
        spec = _couple_spec(_RUNS['driven'])
        spec.physics[1].features += [FeatureSpec('chip', 'heat_source', ['leg_p'], {'Q': 1.0}),
                                     FeatureSpec('network', 'thermal_resistance_matrix')]
        if second:
            spec.physics.append(PhysicsSpec('second', 'heat', features=list(spec.physics[1].features[:2])))
        spec.couplings = couplings(spec)
        messages = [issue.message for issue in validate(spec, registry)
                    if issue.level == 'error' and tuple(issue.path) == ('feature', _HEAT, 'network')]
        checks.add(f'network_{name}', bool(refused) == bool(messages)
                   and (not refused or any(f"coupling '{refused}'" in message for message in messages)), messages)

    def transfer(source, target, expression=f'-1e6*(value - {_T_COLD})'):
        return CouplingSpec(f'{source}_to_{target}', FIELD_TRANSFER, source, target, params={
            'source_field': 'T', 'target_slot': 'volumetric_power', 'expression': expression})

    check('refused', 'peltier', lambda spec: spec.couplings)
    check('accepted', None, lambda spec: [spec.couplings[0], spec.couplings[2]])
    check('transfer_refused', 'heat_to_heat', lambda spec: [transfer(_HEAT, _HEAT)])
    check('constant_transfer_accepted', None, lambda spec: [transfer(_HEAT, _HEAT, '1e6*x')])
    check('exchange_refused', 'second_to_heat',
          lambda spec: [transfer(_HEAT, 'second'), transfer('second', _HEAT)], second=True)
    check('second_source_accepted', None, lambda spec: [transfer('second', _HEAT)], second=True)


def _check(results_by_name):
    """Open: V(x_lo) - V(x_hi) = (S_p - S_n)(T_h - T_c). Driven (R_leg = L / (sigma A), K_leg = k A / L, dT = T_h -
    T_c): Peltier heat (S_p - S_n) T_h I at the hot block, -S_p T_c I at x_lo, S_n T_c I at x_hi; cooling powers Q_c =
    |S| T_c I - I^2 R_leg / 2 - K_leg dT; the hot block takes Q_c,p + Q_c,n + V I; V = I (2 R_leg + R_block) + EMF,
    and V - I R against the EMF."""
    checks = SubChecks()
    seebeck_p, seebeck_n = float32_value(_SEEBECK_P), float32_value(_SEEBECK_N)
    area = _SIDE * _SIDE
    leg_resistance = _LEG / (float32_value(_SIGMA['leg']) * area)
    block_resistance = _BLOCK / (float32_value(_SIGMA['block']) * area)
    conductance = float32_value(_K['leg']) * area / _LEG
    rise = _T_HOT - _T_COLD
    emf = (seebeck_p - seebeck_n) * rise
    open_values = results_by_name['open'].summary()['derived']
    checks.add_relative('open_circuit_emf', open_values['V'], emf, _OPEN_TOLERANCE)
    current = _CURRENT
    resistance = 2.0 * leg_resistance + block_resistance
    joule = 0.5 * current ** 2 * leg_resistance
    cooling_p = seebeck_p * _T_COLD * current - joule - conductance * rise
    cooling_n = -seebeck_n * _T_COLD * current - joule - conductance * rise
    voltage = current * resistance + emf
    expected = {'Pi_hot': (seebeck_p - seebeck_n) * _T_HOT * current, 'Pi_cold_p': -seebeck_p * _T_COLD * current,
                'Pi_cold_n': seebeck_n * _T_COLD * current, 'Qc_p': cooling_p, 'Qc_n': cooling_n,
                'Q_hot': -(cooling_p + cooling_n + voltage * current), 'V': voltage}
    for run in ('driven', _QUADRATIC):
        driven = {name: float(value) for name, value in results_by_name[run].summary()['derived'].items()}
        for name, value in expected.items():
            checks.add_relative(f'{run}_{name}', driven[name], value, _TOLERANCE)
        checks.add_relative(f'{run}_emf', driven['V'] - current * resistance, emf, _EMF_TOLERANCE)
    _check_network_refusal(checks)
    return checks.result()


THERMOELECTRIC_CASES = (
    SelfTestCase(
        name='thermoelectric_couple_tetrahedra',
        label='Heat + electric currents: Seebeck EMF and Peltier heat of a couple on tetrahedra',
        description=(f'A p / n couple as a bar of {_CELL * 1e3:g} mm Kuhn cubes along x ({_LEG * 1e3:g} mm legs, '
                     f'S_p {_SEEBECK_P:g} / S_n {_SEEBECK_N:g} V/K, sigma_dc {_SIGMA["leg"]:g} S/m, k {_K["leg"]:g} '
                     f'W/(m K); a {_BLOCK * 1e3:g} mm copper hot block between them, S = 0), linear elements '
                     '(\'driven\' again on quadratic ones, as \'driven_quadratic\'), '
                     f'heat_currents_seebeck, currents_heat_peltier and currents_heat_joule; heat holds both ends at '
                     f'{_T_COLD:g} K and the block at {_T_HOT:g} K, thermoelectric_junction features on x_lo, x_hi '
                     "and the block; stationary loop (Anderson 3, change tolerance 1e-6). 'open': floating x_lo "
                     f'terminal, its voltage against (S_p - S_n)(T_h - T_c) ({_OPEN_TOLERANCE:g}). \'driven\': '
                     f'{_CURRENT:g} A into x_lo: the Peltier heat (S_p - S_n) T_h I at the block, -S_p T_c I / S_n '
                     'T_c I at the cold ends, the cooling powers |S| T_c I - I^2 R_leg / 2 - K_leg dT, the heat the '
                     f'block takes and the drive voltage I R + EMF ({_TOLERANCE:g}), V - I R against the EMF '
                     f'({_EMF_TOLERANCE:g}). A thermal_resistance_matrix on it is refused while the Peltier coupling '
                     'or a field_transfer of T back into the heat source is on. Exact on linear and '
                     'quadratic elements with held junctions on mesh planes up to the float32 slots and the loop '
                     'tolerance.'),
        specs=lambda: {**{run: _couple_spec(drive) for run, drive in _RUNS.items()},
                       _QUADRATIC: _couple_spec(_RUNS['driven'], 'quadratic')}, check=_check),
)
