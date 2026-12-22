"""Self-tests of field-dependent coefficients solved inside the static potential solvers (field_law.py,
field_law_newton.py): two layers of equal thickness L in series along x, the right one a material law of |E|, at default
settings. The voltage is chosen for a law field E_L = 2000 V/m; V is linear per layer, every order holds it exactly:
    J = s E_1 = J_0 (E / E_L)^n  ->  sigma_dc(E) = (J_0 / E_L) (E / E_L)^(n - 1),  V = (E_1 + E_L) L,  I = J_0 W (H),
    D = eps0 e_1 E_1 = eps0 e(E) E,  e(E) = e_L (1 + (E / E_L)^2).
Fields that are not one-dimensional: a sharp electrode corner in a pure power law, where the scaled field solves the
scaled voltage, so I(2 V) = 2^n I(V) on any mesh; beside a linear layer; and an axisymmetric radial current.
And the study loop on rectangular cells, which iterates such a law damped: it must not call a state converged whose
applied conductivity is not the one of its fields. Specs built fresh, cpu backend; registered by definition."""
import math

from ...core.constants import AXISYMMETRIC, EPS0, GEOMETRY_SETTING, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

_LAYER, _WIDTH = 1e-3, 1e-3            # m: thickness of each layer, W (= H in 3D)
_ELEMENT = 5e-4                        # m
_LAW_FIELD = 2000.0                    # V/m: E_L
_SIGMA, _LINEAR_FIELD = 1e-6, 3000.0   # S/m, V/m of the linear layer: the law is set to carry their J_0
_EPS, _LAW_EPS = 5.0, 2.0              # e_1, e_L: e(E_L) = 2 e_L
_EXACT = 1e-5                          # relative; the Newton solve stops at 1e-6 (uncalibrated)
_CURRENTS, _ELECTROSTATICS = 'electric_currents', 'electrostatics'
_DENSITY = float32_value(_SIGMA) * _LINEAR_FIELD   # A/m^2: J_0
# run -> (exponent n, |E| as the expression writes it, discretization, tetrahedra, current-driven)
_LAW_RUNS = {
    'n3_components': (3, 'hypot(E_x, E_y)', 'linear', False, False),
    'n11_quadratic': (11, 'E_abs', 'quadratic', False, False),
    'n31': (31, 'electric_currents_E_abs', 'linear', False, False),
    'n31_current_driven': (31, 'E_abs', 'linear', False, True),
    'n31_tetrahedra': (31, 'E_abs', 'linear', True, False),
}
# run -> (exponent n, discretization) of a corner electrode in a pure power law, each at V and 2 V
_CORNER_RUNS = {'n5': (5, 'linear'), 'n31': (31, 'linear'), 'n5_quadratic': (5, 'quadratic'),
                'n31_quadratic': (31, 'quadratic')}
_CORNER_SIZE, _CORNER_ELEMENT = 1e-3, 1e-4   # m, square with the electrode in its upper left quarter
_CORNER_VOLTAGE = 1.0                  # V: |E| ~ E_L over the half square
_SCALING = 1e-3                        # relative, of I(2 V) / I(V) = 2^n: n x the 1e-6 of the field and a margin
_CORNER_CURRENT = 3e-6                 # A/m: current-driven runs at I and 2^n I, n = 31
_BALANCE = 1e-6                        # anode + cathode current, relative
_INNER, _OUTER, _HEIGHT = 1e-3, 2e-3, 2e-4   # m, radial current through a ring
_RING_ELEMENT = 5e-5                   # m
_RING_EXPONENT = 11
_RING_TOLERANCE = 1e-3                 # V of the current drive: ~ (cell / radius)^2 / 12 and the slope across a cell
_LOOP_EXPONENT = 21                    # n of the rectangular-cell run
_LOOP_OFFSET = 1e-6                    # relative conductivity at E = 0 of the rectangular-cell run
_LOOP_SETTINGS = {'relaxation': 0.5, 'max_iterations': 8}


def _power_law(field, exponent, offset=0.0) -> str:
    """sigma_dc text of J = J_0 (E / E_L)^n (+ offset x its value at E_L)."""
    return f'{_DENSITY / _LAW_FIELD!r} * ({offset!r} + ({field} / {_LAW_FIELD!r}) ** {exponent - 1})'


def _series_spec(title, type_name, properties, voltage, mesh_kind=TRIANGLE_MESH, order='linear', current=None,
                 study=None):
    """'left' (properties[0]) and 'right' (properties[1]) between 'anode' (x_lo; `voltage`, or the current) and
    'cathode' (x_hi, 0 V)."""
    solid = mesh_kind == TETRAHEDRON_MESH
    depth = {'z0': 0.0, 'z1': _WIDTH} if solid else {}
    drive = {'voltage': voltage} if current is None else {'drive': 'current', 'current': current}
    mesher = {'mesher': 'builtin'} if solid else {}
    return ModelSpec(
        title=f'Self-test: {title}',
        domain=DomainSpec(size_x=2.0 * _LAYER, size_y=_WIDTH, **({'size_z': _WIDTH} if solid else {})),
        geometry=[GeometrySpec(name, 'box' if solid else 'rectangle',
                               {'x0': x0, 'y0': 0.0, 'x1': x0 + _LAYER, 'y1': _WIDTH, **depth})
                  for name, x0 in (('left', 0.0), ('right', _LAYER))],
        materials=[MaterialSpec(f'{name}_material', properties=values, selection=[name])
                   for name, values in zip(('left', 'right'), properties)],
        physics=[PhysicsSpec(type_name, type_name,
                             settings={} if mesh_kind == TENSOR_MESH else {'discretization': order},
                             features=[FeatureSpec('anode', 'voltage', ['x_lo'], drive),
                                       FeatureSpec('cathode', 'voltage', ['x_hi'], {'voltage': 0.0})])],
        meshes=[MeshSpec(name='mesh', kind=mesh_kind, mode='uniform', dx=_ELEMENT, **mesher)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY, settings=dict(study or {})))


_VOLTAGE = (_LINEAR_FIELD + _LAW_FIELD) * _LAYER


def _law_specs():
    specs = {}
    for run, (exponent, field, order, solid, driven) in _LAW_RUNS.items():
        specs[run] = _series_spec(
            f'conductivity law J ~ E^{exponent} in series ({run})', _CURRENTS,
            ({'sigma_dc': _SIGMA}, {'sigma_dc': _power_law(field, exponent)}), _VOLTAGE,
            TETRAHEDRON_MESH if solid else TRIANGLE_MESH, order, current=_DENSITY * _WIDTH if driven else None)
    linear_field = 2.0 * _LAW_EPS * _LAW_FIELD / _EPS
    specs['permittivity'] = _series_spec(
        'permittivity law in series', _ELECTROSTATICS,
        ({'eps_dc': _EPS}, {'eps_dc': f'{_LAW_EPS!r} * (1 + (E_abs / {_LAW_FIELD!r}) ** 2)'}),
        (linear_field + _LAW_FIELD) * _LAYER)
    return specs


def _corner_spec(name, exponent, order, voltage=None, current=None, layer=False):
    """'rod' (upper left quarter, at `voltage` or fed `current`) with a sharp corner toward the grounded y_lo and x_hi
    in the power law, which fills the rod too (a region without current); layer: a linear layer over the lower
    quarter of the height."""
    size = _CORNER_SIZE
    geometry = [GeometrySpec('body', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': size, 'y1': size}),
                GeometrySpec('rod', 'rectangle', {'x0': 0.0, 'y0': 0.5 * size, 'x1': 0.5 * size, 'y1': size})]
    materials = [MaterialSpec('law', properties={'sigma_dc': _power_law('E_abs', exponent)}, selection=['body'])]
    if layer:
        geometry.append(GeometrySpec('layer', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': size, 'y1': 0.25 * size}))
        materials.append(MaterialSpec('linear', properties={'sigma_dc': _SIGMA}, selection=['layer']))
    return ModelSpec(
        title=f'Self-test: electrode corner in a power law ({name})', domain=DomainSpec(size_x=size, size_y=size),
        geometry=geometry, materials=materials,
        physics=[PhysicsSpec(_CURRENTS, _CURRENTS, settings={'discretization': order}, features=[
            FeatureSpec('anode', 'voltage', ['rod'], {'voltage': voltage} if current is None else
                        {'drive': 'current', 'current': current}),
            FeatureSpec('cathode', 'voltage', ['y_lo', 'x_hi'], {'voltage': 0.0})])],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=_CORNER_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _ring_spec():
    """Radial current J_0 at r = _OUTER from 'anode' (r = _INNER) to 'cathode' (r = _OUTER) of an axisymmetric ring."""
    current = _DENSITY * 2.0 * math.pi * _OUTER * _HEIGHT
    return ModelSpec(
        title='Self-test: radial current in a power law', domain=DomainSpec(size_x=_OUTER, size_y=_HEIGHT),
        geometry=[GeometrySpec('ring', 'rectangle', {'x0': _INNER, 'y0': 0.0, 'x1': _OUTER, 'y1': _HEIGHT}),
                  GeometrySpec('core', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _INNER, 'y1': _HEIGHT})],
        materials=[MaterialSpec('law', properties={'sigma_dc': _power_law('E_abs', _RING_EXPONENT)},
                                selection=['ring']),
                   MaterialSpec('metal', properties={'sigma_dc': 1e6 * _SIGMA}, selection=['core'])],
        physics=[PhysicsSpec(_CURRENTS, _CURRENTS, settings={GEOMETRY_SETTING: AXISYMMETRIC}, features=[
            FeatureSpec('anode', 'voltage', ['core'], {'drive': 'current', 'current': current}),
            FeatureSpec('cathode', 'voltage', ['x_hi'], {'voltage': 0.0})])],
        meshes=[MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=_RING_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _shaped_specs():
    specs = {f'{run}_{factor}': _corner_spec(run, exponent, order, factor * _CORNER_VOLTAGE)
             for run, (exponent, order) in _CORNER_RUNS.items() for factor in (1, 2)}
    specs['layer'] = _corner_spec('layer', 31, 'linear', _CORNER_VOLTAGE, layer=True)
    for factor in (1, 2):
        specs[f'current_{factor}'] = _corner_spec('current', 31, 'linear', current=_CORNER_CURRENT * factor ** 31)
    specs['ring'] = _ring_spec()
    return specs


def _loop_specs():
    return {'rectangular': _series_spec(
        f'damped study loop of J ~ E^{_LOOP_EXPONENT}', _CURRENTS,
        ({'sigma_dc': _SIGMA}, {'sigma_dc': _power_law('E_abs', _LOOP_EXPONENT, _LOOP_OFFSET)}), _VOLTAGE, TENSOR_MESH,
        study=_LOOP_SETTINGS)}


def _check_laws(results_by_name):
    """Electrode currents / charges against the closed form; no coupling loop (fixed_point None); the Newton counters
    of the summary report a converged solve."""
    checks, iterations = SubChecks(), {}
    for run, results in results_by_name.items():
        summary = results.summary()
        if run == 'permittivity':
            physics, quantity, expected = _ELECTROSTATICS, 'charge', EPS0 * 2.0 * _LAW_EPS * _LAW_FIELD * _WIDTH
        else:
            solid = _LAW_RUNS[run][3]
            physics, quantity, expected = _CURRENTS, 'current', _DENSITY * _WIDTH * (_WIDTH if solid else 1.0)
        checks.add_relative(f'{run}_anode', results.result(physics, 'anode')[quantity], expected, _EXACT)
        checks.add_relative(f'{run}_cathode', -float(results.result(physics, 'cathode')[quantity]), expected, _EXACT)
        if run == 'n31_current_driven':
            checks.add_relative(f'{run}_voltage', results.result(physics, 'anode')['voltage'], _VOLTAGE, _EXACT)
        counters = summary['solvers'][physics]['counters']
        iterations[run] = counters['field_law_iterations']
        checks.add(f'{run}_no_loop', summary.get('fixed_point') is None and counters['field_law_unconverged'] == 0)
    return checks.result(newton_iterations=iterations)


def _check_shaped(results_by_name):
    """Corner: I(2 V) = 2^n I(V), and V(2^n I) = 2 V(I) with current drives; every run converged with
    balanced electrode currents; ring: V = E_L _OUTER^(1/n) (b^p - a^p) / p, p = 1 - 1 / n, at the current J_0
    through r = b."""
    checks, iterations, currents = SubChecks(), {}, {}
    for run, results in results_by_name.items():
        counters = results.summary()['solvers'][_CURRENTS]['counters']
        iterations[run] = counters['field_law_iterations']
        checks.add_error(f'{run}_unconverged', counters['field_law_unconverged'], 0)
        currents[run], back = (float(results.result(_CURRENTS, name)['current']) for name in ('anode', 'cathode'))
        checks.add_error(f'{run}_balance', abs(currents[run] + back) / abs(currents[run]), _BALANCE)
    for run, (exponent, _) in _CORNER_RUNS.items():
        checks.add_relative(f'{run}_scaling', currents[f'{run}_2'] / currents[f'{run}_1'], 2.0 ** exponent, _SCALING)
    voltages = [float(results_by_name[f'current_{factor}'].result(_CURRENTS, 'anode')['voltage'])
                for factor in (1, 2)]
    checks.add_relative('current_scaling', voltages[1] / voltages[0], 2.0, _SCALING)
    power = 1.0 - 1.0 / _RING_EXPONENT
    checks.add_relative('ring_voltage', results_by_name['ring'].result(_CURRENTS, 'anode')['voltage'],
                        _LAW_FIELD * _OUTER ** (1.0 / _RING_EXPONENT) * (_OUTER ** power - _INNER ** power) / power,
                        _RING_TOLERANCE)
    return checks.result(newton_iterations=iterations, currents=currents)


def _check_loop(results_by_name):
    """The run either ends unconverged or carries the exact current (to 1 %)."""
    results = results_by_name['rectangular']
    fixed_point = results.summary()['fixed_point']
    expected = _DENSITY * _WIDTH
    current = float(results.result(_CURRENTS, 'anode')['current'])
    checks = SubChecks()
    checks.add('no_false_convergence', not fixed_point['converged'] or abs(current / expected - 1.0) < 1e-2,
               value=current, expected=expected, iterations=fixed_point['iterations'])
    return checks.result()


FIELD_LAW_SELFTEST_CASES = (
    SelfTestCase(
        name='potential_field_law_series',
        label='Electric currents / electrostatics: strongly field-dependent layer in series',
        description=(f'Two layers of {_LAYER * 1e3:g} mm in series, cells of {_ELEMENT * 1e3:g} mm, default settings.'
                     f' electric_currents: sigma_dc {_SIGMA:g} S/m against J = J_0 (E / {_LAW_FIELD:g} V/m)^n with n = '
                     '3 (|E| written as hypot(E_x, E_y)), 11 (quadratic elements), 31 (voltage- and current-driven '
                     f'triangles, builtin tetrahedra); electrostatics: eps_dc {_EPS:g} against {_LAW_EPS:g} (1 + (E / '
                     f'{_LAW_FIELD:g})^2). The voltage gives {_LAW_FIELD:g} V/m in the law layer, so the electrode '
                     'currents J_0 W (H), the charge and the voltage of the current drive are known exactly: relative '
                     f'tolerance {_EXACT:g}. No coupling loop may run.'),
        specs=_law_specs, check=_check_laws),
    SelfTestCase(
        name='potential_field_law_corner',
        label='Electric currents: strongly field-dependent material around an electrode corner and in a ring',
        description=('An electrode with a sharp corner in J ~ E^n, n = 5 and 31, linear and quadratic elements: the '
                     f'current at twice the voltage is 2^n times as large (within {_SCALING:g}), whatever the mesh, '
                     'and with a current drive the voltage doubles at 2^n times the current; n = 31 beside a linear '
                     'layer. Axisymmetric: the voltage of a radial current for n = '
                     f'{_RING_EXPONENT} within {_RING_TOLERANCE:g}. Every Newton solve converges and the electrode '
                     f'currents balance within {_BALANCE:g}.'),
        specs=_shaped_specs, check=_check_shaped),
    SelfTestCase(
        name='stationary_loop_false_convergence',
        label='Study loop: a damped strongly field-dependent conductivity is not reported as converged',
        description=(f'The J ~ E^{_LOOP_EXPONENT} stack on rectangular cells, where the study loop iterates '
                     f'sigma_dc(E) with relaxation {_LOOP_SETTINGS["relaxation"]:g} and at most '
                     f'{_LOOP_SETTINGS["max_iterations"]} iterations: the first update makes the layer conduct many '
                     'decades too well, V then stops changing. The run must end with fixed_point converged False '
                     '(or at the exact current).'),
        specs=_loop_specs, check=_check_loop),
)
