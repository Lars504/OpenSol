"""Self-tests of field-dependent materials in electric_currents_transient (field_law_transient.py) on two layers of
equal thickness L in series along x, 'linear' (sigma, e_1) at the ground x_lo and 'law' at the terminal x_hi. V is
linear per layer, so the elements hold the lumped network of the two layer fields exactly:
    J_law(E) + d D_law(E) / dt = s E_1 + eps0 e_1 dE_1 / dt,      E_1 + E = V / L,
    J_law = J_0 (E / E_L)^n,   D_law = eps0 e_L (1 + b (E / E_L)^2) E   (b = 0: a constant permittivity).
Runs: many steps far longer than the relaxation time to the steady state (E = E_L, J = J_0); a few steps against the
network stepped by the same scheme, each step solved by bisection; an insulating pair charged by a current (D = I t /
W); and a law the solver leaves to the step before, whose lag it must report. Specs built fresh, cpu backend; registered
by definition_transient."""
from ...core.constants import EPS0, TRIANGLE_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, last_value
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_transient import CURRENTS_TRANSIENT_TYPE_NAME

_PHYSICS = 'currents'
_LAYER, _WIDTH, _ELEMENT = 1e-3, 1e-3, 5e-4   # m (1 m out of plane)
_SIGMA, _LINEAR_FIELD = 1e-6, 3000.0     # S/m, V/m of the linear layer at J_0
_LAW_FIELD = 2000.0                      # V/m: E_L
_EPS, _LAW_EPS = 5.0, 2.0                # e_1, e_L
_DENSITY = float32_value(_SIGMA) * _LINEAR_FIELD   # A/m^2: J_0
_VOLTAGE = (_LINEAR_FIELD + _LAW_FIELD) * _LAYER   # V: E = E_L in the steady state
_EXACT = 1e-5             # relative: the Newton solve of a step stops at 1e-6 (uncalibrated)
_PROBE_EXACT = 1e-5       # float32 probes on top
_BALANCE = 1e-9           # terminal + ground current, relative: round-off, no Newton tolerance in it (uncalibrated)
# Steady state: relaxation time eps0 (e_1 + e_L) / (s + n J_0 / E_L) = 3.5 us (n = 11), 1.3 us (n = 31); after the
# switch-on the law layer holds 3571 V/m and conducts 600 (6e7) times J_0. 12 steps leave (3.5 / 23.5)^12 = 1e-10
_LONG_STEP, _LONG_STEPS = 2e-5, 12
_SERIES_RESISTOR, _SERIES_TEXT = 1e5, '100k'   # Ohm of the circuit run
# run -> (n, scheme, discretization, initial, through the resistor, steps)
_STEADY_RUNS = {'n11': (11, 'backward_euler', 'quadratic', 'rest', False, _LONG_STEPS),
                'n31': (31, 'backward_euler', 'linear', 'rest', False, _LONG_STEPS),
                'n31_bdf2': (31, 'bdf2', 'linear', 'rest', False, _LONG_STEPS),
                'n31_circuit': (31, 'backward_euler', 'linear', 'rest', True, _LONG_STEPS),
                'n31_stationary': (31, 'backward_euler', 'linear', 'stationary', False, 2)}
_STEP = 5e-6                             # s: about the relaxation time
_STEP_EXPONENT, _CURVATURE = 5, 1.0      # n and b of the stepped runs
_STEP_RUNS = {'backward_euler': 3, 'bdf2': 5}   # scheme -> steps (BDF2 from the third on)
_CHARGE_STEPS = 6
_CHARGE = 2.0 * EPS0 * _LAW_EPS * _LAW_FIELD   # C/m^2 at the end of the charging: E = E_L with b = 1
_LAG_EXPONENT = 11
_WEAK_CURVATURE = 1e-3                   # sigma (1 + this (E / E_L)^2): a lag far below the reported 10 %


def _conductivity(exponent) -> str:
    return f'{_DENSITY / _LAW_FIELD!r} * (E_abs / {_LAW_FIELD!r}) ** {exponent - 1}'


def _permittivity() -> str:
    return f'{_LAW_EPS!r} * (1 + {_CURVATURE!r} * (E_abs / {_LAW_FIELD!r}) ** 2)'


def _spec(title, law, settings, steps, drive=None, linear_sigma=_SIGMA, netlist=''):
    """Layer 'linear' [0, L], 'law' [L, 2 L] with the material properties `law`; 'drive' on x_hi (None: _VOLTAGE)."""
    boxes = {'linear': 0.0, 'law': _LAYER}
    geometry = [GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x0 + _LAYER, 'y1': _WIDTH})
                for name, x0 in boxes.items()]
    geometry.append(GeometrySpec('inside', 'point', {'x': 1.4 * _LAYER, 'y': 0.4 * _WIDTH}))
    features = [FeatureSpec('drive', 'terminal', ['x_hi'], drive or {'drive': 'voltage', 'voltage': _VOLTAGE}),
                FeatureSpec('ground', 'ground', ['x_lo']),
                FeatureSpec('field', 'probe', ['inside'], {'component': 'E_abs'})]
    if netlist:
        features.append(FeatureSpec('circuit', 'external_circuit', [], {'netlist': netlist}))
    materials = {'linear': {'sigma_dc': linear_sigma, 'eps_dc': _EPS}, 'law': law}
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=2.0 * _LAYER, size_y=_WIDTH), geometry=geometry,
        materials=[MaterialSpec(f'{name}_material', properties=values, selection=[name])
                   for name, values in materials.items()],
        physics=[PhysicsSpec(_PHYSICS, CURRENTS_TRANSIENT_TYPE_NAME,
                             settings={'discretization': 'linear', 'thickness': 1.0, **settings}, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': steps * settings['time_step']}),
        derived_values=[DerivedValueSpec('electric_energy', f'{_PHYSICS}_electric_energy', operation='expression')])


def _steady_specs():
    specs = {}
    for run, (exponent, scheme, order, initial, circuit, steps) in _STEADY_RUNS.items():
        source = _VOLTAGE + _SERIES_RESISTOR * _DENSITY * _WIDTH
        specs[run] = _spec(
            f'conductivity law J ~ E^{exponent} in time ({run})',
            {'sigma_dc': _conductivity(exponent), 'eps_dc': _LAW_EPS},
            {'time_step': _LONG_STEP, 'time_scheme': scheme, 'discretization': order, 'initial': initial}, steps,
            drive={'drive': 'circuit'} if circuit else None,
            netlist=f'V1 in 0 DC {source!r}\nR1 in t {_SERIES_TEXT}\nX1 t 0 drive' if circuit else '')
    return specs


def _step_specs():
    specs = {scheme: _spec(f'field-dependent conductivity and permittivity, stepped ({scheme})',
                           {'sigma_dc': _conductivity(_STEP_EXPONENT), 'eps_dc': _permittivity()},
                           {'time_step': _STEP, 'time_scheme': scheme}, steps) for scheme, steps in _STEP_RUNS.items()}
    current = _CHARGE * _WIDTH / (_CHARGE_STEPS * _STEP)
    specs['charge'] = _spec('field-dependent permittivity charged by a current', {'eps_dc': _permittivity()},
                            {'time_step': _STEP}, _CHARGE_STEPS, linear_sigma=0.0,
                            drive={'drive': 'current', 'current': current})
    return specs


def _lag_specs():
    """sigma_dc_xx, a component: the solver leaves its law to the value of the step before."""
    weak = f'{_SIGMA!r} * (1 + {_WEAK_CURVATURE!r} * (E_abs / {_LAW_FIELD!r}) ** 2)'
    return {run: _spec(f'conductivity of the step before ({run})',
                       {'sigma_dc_xx': text, 'sigma_dc_yy': _SIGMA, 'eps_dc': _LAW_EPS}, {'time_step': _LONG_STEP}, 3)
            for run, text in (('strong', _conductivity(_LAG_EXPONENT)), ('weak', weak))}


def _table(results, feature) -> dict:
    """{column: [values]} of a terminal / ground series table."""
    result = results.result(_PHYSICS, feature)
    return {name: [float(row[index]) for row in result['rows']] for index, name in enumerate(result['columns'])}


def _counters(results) -> dict:
    return results.summary()['solvers'][_PHYSICS]['counters']


def _check_balance(checks, run, results) -> dict:
    """Terminal + ground current of every step against the largest one; returns the terminal's table."""
    table, ground = _table(results, 'drive'), _table(results, 'ground')
    scale = max(abs(current) for current in table['current'][1:])
    checks.add_error(f'{run}_balance', max(abs(a + b) for a, b in zip(table['current'][1:], ground['current'][1:]))
                     / scale, _BALANCE)
    return table


def _check_steady(results_by_name):
    """Terminal current J_0 W, |E| = E_L and the terminal voltage at the end (the stationary start: from its first step
    on); no reported lag."""
    checks, iterations = SubChecks(), {}
    for run, (_, _, _, initial, _, _) in _STEADY_RUNS.items():
        results = results_by_name[run]
        table = _check_balance(checks, run, results)
        checks.add_relative(f'{run}_current', table['current'][-1], _DENSITY * _WIDTH, _EXACT)
        checks.add_relative(f'{run}_voltage', table['voltage'][-1], _VOLTAGE, _EXACT)
        checks.add_relative(f'{run}_field', last_value(results, _PHYSICS, 'field'), _LAW_FIELD, _PROBE_EXACT)
        if initial == 'stationary':
            checks.add_error(f'{run}_at_rest', max(abs(current / (_DENSITY * _WIDTH) - 1.0)
                                                   for current in table['current']), _EXACT)
        counters = _counters(results)
        iterations[run] = counters['field_law_iterations']
        checks.add(f'{run}_no_lag', 'material_lag_steps' not in counters)
    return checks.result(newton_iterations=iterations)


def _law_displacement(field) -> float:
    return EPS0 * _LAW_EPS * (1.0 + _CURVATURE * (field / _LAW_FIELD) ** 2) * field


def _law_energy(field) -> float:
    """int E dD [J/m^3]."""
    return EPS0 * _LAW_EPS * (0.5 * field ** 2 + 0.75 * _CURVATURE * field ** 4 / _LAW_FIELD ** 2)


def _root(function, low, high) -> float:
    """Zero of a rising function by bisection to the last bit."""
    for _ in range(200):
        middle = 0.5 * (low + high)
        if function(middle) > 0.0:
            high = middle
        else:
            low = middle
    return 0.5 * (low + high)


def _stepped_network(times, scheme) -> tuple:
    """(law fields, conduction, displacement current densities of the law layer) per time after the switch-on at rest,
    on the run's own steps (BDF2 from the third one, as the solver restarts)."""
    from ...core.time_stepping import bdf_coefficients   # lazy: selftests import no numerics at module level
    sigma, eps = float32_value(_SIGMA), EPS0 * _EPS
    total = _VOLTAGE / _LAYER
    points, fields, conduction, displacement = [(0.0, 0.0)], [0.0], [0.0], [0.0]   # points: (D_law, D_1)
    for n in range(1, len(times)):
        dt = times[n] - times[n - 1]
        previous = times[n - 1] - times[n - 2] if scheme == 'bdf2' and n >= 3 else None
        c0, weight, weight_previous = bdf_coefficients(dt, previous, scheme)
        history = [weight * value for value in points[-1]]
        if weight_previous:
            history = [h + weight_previous * value for h, value in zip(history, points[-2])]

        def currents(field):
            return (_DENSITY * (field / _LAW_FIELD) ** _STEP_EXPONENT,
                    (c0 * _law_displacement(field) - history[0]) / dt,
                    sigma * (total - field) + (c0 * eps * (total - field) - history[1]) / dt)

        def excess(field):
            own, rate, other = currents(field)
            return own + rate - other
        field = _root(excess, 0.0, total)
        own, rate, _ = currents(field)
        fields.append(field)
        conduction.append(own)
        displacement.append(rate)
        points.append((_law_displacement(field), eps * (total - field)))
    return fields, conduction, displacement


def _check_steps(results_by_name):
    """Every step's conduction and displacement current at the terminal (the law layer's) and the last field and stored
    energy against the network; the charging: voltage at D = I t / W, the whole current displacement."""
    checks, iterations = SubChecks(), {}
    for scheme in _STEP_RUNS:
        results = results_by_name[scheme]
        table = _check_balance(checks, scheme, results)
        fields, conduction, displacement = _stepped_network(table['time'], scheme)
        scale = max(abs(a + b) for a, b in zip(conduction, displacement)) * _WIDTH
        for name, expected in (('conduction_current', conduction), ('displacement_current', displacement)):
            checks.add_error(f'{scheme}_{name}', max(abs(a - b * _WIDTH) for a, b in zip(table[name][1:], expected[1:]))
                             / scale, _EXACT)
        checks.add_relative(f'{scheme}_field', last_value(results, _PHYSICS, 'field'), fields[-1], _PROBE_EXACT)
        linear_field = _VOLTAGE / _LAYER - fields[-1]
        checks.add_relative(f'{scheme}_electric_energy', results.summary()['derived']['electric_energy'],
                            (_law_energy(fields[-1]) + 0.5 * EPS0 * _EPS * linear_field ** 2) * _LAYER * _WIDTH, _EXACT)
        iterations[scheme] = _counters(results)['field_law_iterations']
    table = _check_balance(checks, 'charge', results_by_name['charge'])
    expected = []
    for time in table['time'][1:]:
        density = _CHARGE * time / (_CHARGE_STEPS * _STEP)
        field = _root(lambda trial: _law_displacement(trial) - density, 0.0, 10.0 * _LAW_FIELD)
        expected.append((field + density / (EPS0 * _EPS)) * _LAYER)
    checks.add_error('charge_voltage', max(abs(a - b) for a, b in zip(table['voltage'][1:], expected)) / expected[-1],
                     _EXACT, value=table['voltage'][-1], expected=expected[-1])
    checks.add_error('charge_all_displacement', max(abs(a / b - 1.0) for a, b in zip(
        table['displacement_current'][1:], table['current'][1:])), _BALANCE)
    iterations['charge'] = _counters(results_by_name['charge'])['field_law_iterations']
    return checks.result(newton_iterations=iterations)


def _check_lag(results_by_name):
    """material_lag_steps counts the steps whose value was off by more than the solver's limit (its warning goes with
    the first)."""
    checks = SubChecks()
    strong, weak = (_counters(results_by_name[run]) for run in ('strong', 'weak'))
    checks.add('strong_reported', strong.get('material_lag_steps', 0) >= 1, value=strong.get('material_lag_steps', 0),
               largest_lag=strong.get('material_largest_lag'))
    checks.add('weak_quiet', 'material_lag_steps' not in weak)
    checks.add('not_solved_inside', 'field_law_iterations' not in strong)
    return checks.result()


FIELD_LAW_TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_transient_field_law_steady',
        label='Electric currents, transient: J ~ E^n layer stepped to its steady state with long steps',
        description=(f'Two layers of {_LAYER * 1e3:g} mm in series switched onto {_VOLTAGE:g} V: sigma_dc {_SIGMA:g} '
                     f'S/m against J = J_0 (E / {_LAW_FIELD:g} V/m)^n, n = 11 (quadratic elements) and 31 (backward '
                     f'Euler, BDF2, behind a resistor of an external circuit, stationary start). {_LONG_STEP * 1e6:g} '
                     'us steps, 6 to 15 relaxation times. The end current J_0 W and the field are known exactly '
                     f'(within {_EXACT:g}); terminal and ground currents balance within {_BALANCE:g}.'),
        specs=_steady_specs, check=_check_steady),
    SelfTestCase(
        name='currents_transient_field_law_steps',
        label='Electric currents, transient: field-dependent conductivity and permittivity, step by step',
        description=(f'The layer with J ~ E^{_STEP_EXPONENT} and eps_dc = {_LAW_EPS:g} (1 + (E / {_LAW_FIELD:g})^2): '
                     'conduction and displacement current of every backward-Euler / BDF2 step against the two-layer '
                     'network whose step equation is solved by bisection, and the stored energy int E dD. Without '
                     'conduction and charged by a current the voltage is the one of D = I t / W after every step '
                     f'(charge conserved). Relative tolerance {_EXACT:g}.'),
        specs=_step_specs, check=_check_steps),
    SelfTestCase(
        name='currents_transient_material_lag',
        label='Electric currents, transient: a conductivity taken from the step before is reported',
        description=(f'The J ~ E^{_LAG_EXPONENT} law as the component sigma_dc_xx, which the solver does not solve '
                     'itself: with steps far too long for it the run must count (and warn of) lagging steps; a '
                     'conductivity that hardly depends on the field must not be reported.'),
        specs=_lag_specs, check=_check_lag),
)
