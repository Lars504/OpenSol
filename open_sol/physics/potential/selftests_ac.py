"""Self-tests of electric_currents_ac (PotentialACFEMPhysics): a lossy-dielectric bar on builtin Kuhn tetrahedra
(voltage and current drives), two layers in series on planar triangles (Maxwell-Wagner impedance) and a radial
resistor-capacitor on axisymmetric triangles, each against its closed form; the terminal and ground currents sum to
zero and the terminal power equals joule_loss. Specs built fresh; registered by definition_ac."""
import cmath
import math

from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)

CURRENTS_AC_TYPE_NAME = 'electric_currents_ac'   # = definition_ac.CURRENTS_AC_TYPE_NAME (not imported)
_PHYSICS = 'currents_ac'
_EXACT = 1e-9          # piecewise linear V lies in the P1 / P2 space: float64 solve and quadrature only
_TOTALS = ('joule_loss', 'electric_energy')   # scalar outputs read back as derived values of the same name


def _spec(title, size, features, mesh, materials, geometry=(), settings=None):
    """Stationary one-physics model (cpu backend, Automatic host SuperLU); size (x, y) or (x, y, z). The summary only
    carries declared derived values, so each _TOTALS scalar is one (operation 'expression')."""
    domain = DomainSpec(size_x=size[0], size_y=size[1]) if len(size) == 2 else DomainSpec(
        size_x=size[0], size_y=size[1], size_z=size[2])
    return ModelSpec(
        title=title, domain=domain, geometry=list(geometry), materials=list(materials),
        physics=[PhysicsSpec(_PHYSICS, CURRENTS_AC_TYPE_NAME, settings=dict(settings or {}), features=list(features))],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec(name, f'{_PHYSICS}_{name}', operation='expression') for name in _TOTALS])


def _on_gpu(spec):
    """The spec on the gpu backend (Automatic 'linear': cuDSS with nvmath-python)."""
    spec.solver_defaults = SolverDefaultsSpec(backend='gpu')
    return spec


def _admittivity(sigma, eps, frequency):
    """sigma + j omega eps0 eps of the float32 material arrays."""
    return float32_value(sigma) + 2j * math.pi * frequency * EPS0 * float32_value(eps)


def _terminal(results, name):
    result = results.result(_PHYSICS, name)
    return (complex(float(result['voltage_re']), float(result['voltage_im'])),
            complex(float(result['current_re']), float(result['current_im'])), float(result['power']))


def _ground_current(results, name):
    result = results.result(_PHYSICS, name)
    return complex(float(result['current_re']), float(result['current_im']))


def _derived(results, name):
    """Declared derived value `name` (a _TOTALS scalar of the physics); float() also reads 'nan'."""
    return float(results.summary()['derived'][name])


def _add_circuit_checks(checks, run, results, expected_admittance, tolerance, joule_expected=None,
                        energy_expected=None):
    """Admittance I / V of terminal 'drive' against the closed form, |I_drive + I_ground| / |I_drive|, the terminal
    power against joule_loss and (given) joule_loss / electric_energy against theirs."""
    voltage, current, power = _terminal(results, 'drive')
    admittance = current / voltage
    checks.add_error(f'{run}_admittance', abs(admittance - expected_admittance) / abs(expected_admittance), tolerance,
                     measured=[admittance.real, admittance.imag],
                     expected=[expected_admittance.real, expected_admittance.imag])
    checks.add_error(f'{run}_current_balance', abs(current + _ground_current(results, 'ground')) / abs(current),
                     _EXACT)
    joule = _derived(results, 'joule_loss')
    checks.add_error(f'{run}_power_identity', abs(power - joule) / abs(joule), _EXACT)
    if joule_expected is not None:
        checks.add_relative(f'{run}_joule_loss', joule, joule_expected, tolerance)
    if energy_expected is not None:
        checks.add_relative(f'{run}_electric_energy', _derived(results, 'electric_energy'), energy_expected,
                            tolerance)
    return admittance


# ---- currents_ac_fem3d_lossy_bar ----
_BAR_SIZE = (2e-3, 1e-3, 1e-3)       # m, along x between the terminal (x_lo) and the ground (x_hi)
_BAR_CELL = 2.5e-4                   # m, Kuhn cubes
_BAR_SIGMA, _BAR_EPS = 1e-3, 10.0    # S/m, 1: conduction and displacement comparable at _BAR_FREQUENCY
_BAR_FREQUENCY = 1e6                 # Hz
_BAR_VOLTAGE, _BAR_PHASE = 2.0, 30.0     # V, deg (voltage drive)
_BAR_CURRENT = 1e-6                  # A (current drive: a floating equipotential terminal)
_BAR_RUNS = {'quadratic_voltage': ('quadratic', 'voltage'), 'linear_current': ('linear', 'current')}


def _bar_spec(order, drive):
    drive_params = ({'drive': 'voltage', 'voltage': _BAR_VOLTAGE, 'phase': _BAR_PHASE} if drive == 'voltage'
                    else {'drive': 'current', 'current': _BAR_CURRENT, 'phase': 0.0})
    return _spec(f'AC currents: lossy dielectric bar on tetrahedra ({order}, {drive} drive)', _BAR_SIZE,
                 [FeatureSpec('drive', 'terminal', ['x_lo'], drive_params),
                  FeatureSpec('ground', 'ground', ['x_hi'])],
                 MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_BAR_CELL, mesher='builtin'),
                 [MaterialSpec('lossy', properties={'sigma_dc': _BAR_SIGMA, 'eps_dc': _BAR_EPS}, selection=['all'])],
                 settings={'frequency': _BAR_FREQUENCY, 'discretization': order})


def _check_bar(results_by_name):
    """Y = (sigma + j omega eps0 eps) A / L exactly (linear V); joule_loss = Re(Y) |V|^2 / 2 and electric_energy = C
    |V|^2 / 4, C = eps0 eps A / L, at the solved terminal voltage."""
    length, area = _BAR_SIZE[0], _BAR_SIZE[1] * _BAR_SIZE[2]
    expected = _admittivity(_BAR_SIGMA, _BAR_EPS, _BAR_FREQUENCY) * area / length
    capacitance = EPS0 * float32_value(_BAR_EPS) * area / length
    checks = SubChecks()
    for run, results in results_by_name.items():
        voltage, _, _ = _terminal(results, 'drive')
        _add_circuit_checks(checks, run, results, expected, _EXACT,
                            joule_expected=0.5 * expected.real * abs(voltage) ** 2,
                            energy_expected=0.25 * capacitance * abs(voltage) ** 2)
    return checks.result(expected_admittance=[expected.real, expected.imag])


# ---- currents_ac_layered_planar ----
_LAYER_SIZE = (2e-3, 1e-3)           # m; the interface at x = 1 mm is a mesh line (object outline)
_LAYER_X = 1e-3
_LAYERS = {'left': (1e-2, 4.0), 'right': (1e-4, 40.0)}   # (sigma_dc S/m, eps_dc)
_LAYER_FREQUENCY = 1e5               # Hz: the right layer is displacement-dominated
_LAYER_THICKNESS = 5e-3              # m out of plane
_LAYER_ELEMENT = 2e-4                # m (linear V per layer: exact on any size)


def _layered_spec(order):
    geometry = [GeometrySpec('left', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _LAYER_X, 'y1': _LAYER_SIZE[1]}),
                GeometrySpec('right', 'rectangle', {'x0': _LAYER_X, 'y0': 0.0, 'x1': _LAYER_SIZE[0],
                                                    'y1': _LAYER_SIZE[1]})]
    return _spec(f'AC currents: two layers in series on planar triangles ({order})', _LAYER_SIZE,
                 [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'voltage', 'voltage': 1.0}),
                  FeatureSpec('ground', 'ground', ['x_hi'])],
                 MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_LAYER_ELEMENT),
                 [MaterialSpec(f'{name}_material', properties={'sigma_dc': sigma, 'eps_dc': eps}, selection=[name])
                  for name, (sigma, eps) in _LAYERS.items()],
                 geometry=geometry,
                 settings={'frequency': _LAYER_FREQUENCY, 'discretization': order, 'thickness': _LAYER_THICKNESS})


def _check_layered(results_by_name):
    """Z = sum_k d_k / (Y_k W t) of the two layers in series (exact: V is linear per layer)."""
    widths = {'left': _LAYER_X, 'right': _LAYER_SIZE[0] - _LAYER_X}
    impedance = sum(widths[name] / (_admittivity(sigma, eps, _LAYER_FREQUENCY) * _LAYER_SIZE[1] * _LAYER_THICKNESS)
                    for name, (sigma, eps) in _LAYERS.items())
    checks = SubChecks()
    for run, results in results_by_name.items():
        _add_circuit_checks(checks, run, results, 1.0 / impedance, _EXACT)
    return checks.result(expected_impedance=[impedance.real, impedance.imag])


# ---- currents_ac_coax_axisymmetric ----
_COAX_INNER, _COAX_OUTER, _COAX_HEIGHT = 1e-3, 3e-3, 1e-3   # m: a, b, h
_COAX_SIGMA, _COAX_EPS = 1e-3, 5.0
_COAX_FREQUENCY = 2e6                # Hz: omega eps0 eps = 0.56 sigma
_COAX_ELEMENT = 1e-4                 # m
_COAX_TOLERANCES = {'quadratic': 1e-3, 'linear': 1e-2}   # V = ln r is not in the element space


def _coax_spec(order):
    """The core [0, a] x [0, h] outline is the terminal (its interior is an equipotential), the shell [a, b] the lossy
    medium, x_hi = r = b the ground; z faces insulating."""
    geometry = [GeometrySpec('core', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _COAX_INNER, 'y1': _COAX_HEIGHT}),
                GeometrySpec('shell', 'rectangle', {'x0': _COAX_INNER, 'y0': 0.0, 'x1': _COAX_OUTER,
                                                    'y1': _COAX_HEIGHT})]
    return _spec(f'AC currents: radial RC on axisymmetric triangles ({order})', (_COAX_OUTER, _COAX_HEIGHT),
                 [FeatureSpec('drive', 'terminal', ['core'], {'drive': 'voltage', 'voltage': 1.0}),
                  FeatureSpec('ground', 'ground', ['x_hi'])],
                 MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_COAX_ELEMENT),
                 [MaterialSpec('medium', properties={'sigma_dc': _COAX_SIGMA, 'eps_dc': _COAX_EPS},
                               selection=['shell'])],
                 geometry=geometry,
                 settings={'frequency': _COAX_FREQUENCY, 'discretization': order, 'geometry': 'axisymmetric'})


def _check_coax(results_by_name):
    """Y = 2 pi h (sigma + j omega eps0 eps) / ln(b / a) of the whole ring."""
    expected = (2.0 * math.pi * _COAX_HEIGHT * _admittivity(_COAX_SIGMA, _COAX_EPS, _COAX_FREQUENCY)
                / math.log(_COAX_OUTER / _COAX_INNER))
    checks = SubChecks()
    phases = {}
    for run, results in results_by_name.items():
        admittance = _add_circuit_checks(checks, run, results, expected, _COAX_TOLERANCES[run])
        phases[run] = math.degrees(cmath.phase(admittance))
    return checks.result(expected_admittance=[expected.real, expected.imag], admittance_phase_deg=phases)


# ---- currents_ac_circuit_rlc ----
_RLC_SIZE = (2e-3, 1e-3)              # m, planar bar between the terminal (x_lo) and the ground (x_hi)
_RLC_SIGMA, _RLC_EPS = 1e-2, 4.0
_RLC_FREQUENCY = 1e5                  # Hz
_RLC_THICKNESS = 5e-3                 # m
_RLC_PARTS = {'L1': 1e-2, 'R1': 1e4, 'C1': 1e-10}   # H, Ohm, F
_RLC_NETLIST = ('* source, series L and R, C across the bar\nV1 in 0 AC 1\nL1 in m 10m\nR1 m t 10k\nC1 t 0 100p\n'
                'X1 t 0 drive')


def _rlc_spec():
    return _spec('AC currents: bar driven through an RLC circuit (planar triangles)', _RLC_SIZE,
                 [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'circuit'}),
                  FeatureSpec('ground', 'ground', ['x_hi']),
                  FeatureSpec('circuit', 'external_circuit', [], {'netlist': _RLC_NETLIST})],
                 MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_LAYER_ELEMENT),
                 [MaterialSpec('bar', properties={'sigma_dc': _RLC_SIGMA, 'eps_dc': _RLC_EPS}, selection=['all'])],
                 settings={'frequency': _RLC_FREQUENCY, 'discretization': 'linear', 'thickness': _RLC_THICKNESS})


def _circuit_current(results, element):
    for row in results.result(_PHYSICS, 'circuit')['rows']:
        if row[0] == element:
            return complex(float(row[4]), float(row[5]))
    raise KeyError(f'circuit result has no element {element!r}')


def _check_rlc(results_by_name):
    """Bar admittance Y = (sigma + j omega eps0 eps) W t / L (exact); I_R1 = 1 V / (j omega L1 + R1 + 1 / (Y + j omega
    C1)), the terminal voltage I_R1 / (Y + j omega C1) and its current Y V_t."""
    results = results_by_name['rlc']
    omega = 2.0 * math.pi * _RLC_FREQUENCY
    bar = _admittivity(_RLC_SIGMA, _RLC_EPS, _RLC_FREQUENCY) * _RLC_SIZE[1] * _RLC_THICKNESS / _RLC_SIZE[0]
    shunt = bar + 1j * omega * _RLC_PARTS['C1']
    series = 1.0 / (1j * omega * _RLC_PARTS['L1'] + _RLC_PARTS['R1'] + 1.0 / shunt)
    voltage_expected = series / shunt
    voltage, current, _ = _terminal(results, 'drive')
    checks = SubChecks()
    for name, value, expected in (('R1_current', _circuit_current(results, 'R1'), series),
                                  ('terminal_voltage', voltage, voltage_expected),
                                  ('terminal_current', current, bar * voltage_expected)):
        checks.add_error(name, abs(value - expected) / abs(expected), _EXACT, measured=[value.real, value.imag],
                         expected=[expected.real, expected.imag])
    checks.add_error('current_balance', abs(current + _ground_current(results, 'ground')) / abs(current), _EXACT)
    _check_dc(checks, results_by_name['dc'])
    for name, error in _netlist_identity_errors().items():
        checks.add_error(name, error, _EXACT)
    return checks.result()


# 0 Hz: DC conduction through the same circuit with a DC source (L1 shorted, C1 open)
_DC_NETLIST = _RLC_NETLIST.replace('V1 in 0 AC 1', 'V1 in 0 DC 1')


def _dc_spec():
    spec = _rlc_spec()
    spec.title = 'DC currents: bar driven through a circuit at 0 Hz (planar triangles)'
    physics = spec.physics[0]
    physics.settings['frequency'] = 0.0
    physics.features[-1].params['netlist'] = _DC_NETLIST
    return spec


def _check_dc(checks, results):
    """I_R1 = 1 V / (R1 + R_bar), R_bar = L / (sigma W t) (L1 shorted, C1 open), the terminal voltage I R_bar, the
    DC power V I = joule_loss = int sigma E^2 (not halved)."""
    resistance = _RLC_SIZE[0] / (float32_value(_RLC_SIGMA) * _RLC_SIZE[1] * _RLC_THICKNESS)
    expected = 1.0 / (_RLC_PARTS['R1'] + resistance)
    voltage, current, power = _terminal(results, 'drive')
    for name, value, target in (('dc_R1_current', _circuit_current(results, 'R1'), expected),
                                ('dc_terminal_voltage', voltage, expected * resistance),
                                ('dc_terminal_current', current, expected),
                                ('dc_C1_current', _circuit_current(results, 'C1') + expected, expected)):
        checks.add_error(name, abs(value - target) / abs(target), _EXACT, measured=[value.real, value.imag])
    checks.add_error('dc_power', abs(power - expected ** 2 * resistance) / (expected ** 2 * resistance), _EXACT)
    checks.add_error('dc_joule', abs(_derived(results, 'joule_loss') - power) / power, _EXACT)


class _NoField:
    """A field physics without ports (the pure-netlist identities)."""
    omega = 2.0 * math.pi * 1e3

    @staticmethod
    def circuit_ports(host):
        return []

    @staticmethod
    def circuit_solve(rhs):
        return rhs


# K transformer (harmonic) and E / F / G / H sources (stationary) against their closed forms
_TRANSFORMER = 'V1 p 0 AC 1\nL1 p 0 1m\nL2 s 0 4m\nK1 L1 L2 0.5\nR2 s 0 10'
_CONTROLLED = ('V1 a 0 DC 2\nR1 a 0 1k\nE1 b 0 a 0 3\nR2 b 0 2k\nH1 c 0 V1 100\nR3 c 0 1k\nG1 0 d a 0 1m\n'
               'R4 d 0 500\nF1 0 e V1 2\nR5 e 0 250')


def _netlist_identity_errors() -> dict:
    """Relative errors of core.circuit against hand solutions: the K1-coupled primary current 1 / (j w L1 + w^2 M^2 /
    (R2 + j w L2)) and secondary current; v(b) = 3 v(a), v(c) = 100 I(V1), v(d) = 1m v(a) 500, v(e) = 2 I(V1) 250 with
    I(V1) = -2 mA (the branch current from n+ through the source)."""
    import numpy as np   # lazy: selftests import no numerics at module level
    from ...core.circuit import FieldCircuit
    field = _NoField()
    omega = field.omega
    transformer = FieldCircuit(_TRANSFORMER, 'transformer')
    transformer.solve_harmonic(field, None, np.zeros(1, dtype=np.complex128))
    mutual = 0.5 * math.sqrt(1e-3 * 4e-3)
    primary = 1.0 / (1j * omega * 1e-3 + omega ** 2 * mutual ** 2 / (10.0 + 1j * omega * 4e-3))
    secondary = -1j * omega * mutual * primary / (10.0 + 1j * omega * 4e-3)
    errors = {'k_primary': abs(transformer.last['L1'][1] - primary) / abs(primary),
              'k_secondary': abs(transformer.last['L2'][1] - secondary) / abs(secondary)}
    controlled = FieldCircuit(_CONTROLLED, 'controlled')
    controlled.solve_stationary(field, None, np.zeros(1, dtype=np.complex128))
    expected = {'R2': 6.0, 'R3': -0.2, 'R4': 1.0, 'R5': -1.0}
    for element, voltage in expected.items():
        errors[f'controlled_{element}'] = abs(controlled.last[element][0] - voltage) / abs(voltage)
    errors['controlled_kind'] = 0.0 if controlled.last_kind == 'stationary' else 1.0
    return errors


CURRENTS_AC_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_ac_circuit_rlc',
        label='Electric currents AC / DC: terminal driven by an external RLC circuit',
        description=(f'electric_currents_ac on planar triangles: a {_RLC_SIZE[0] * 1e3:g} x {_RLC_SIZE[1] * 1e3:g} mm '
                     f'bar (sigma_dc {_RLC_SIGMA:g} S/m, eps_dc {_RLC_EPS:g}, thickness {_RLC_THICKNESS * 1e3:g} mm) '
                     'whose x_lo terminal (drive circuit) hangs in the netlist '
                     f"'{'; '.join(_RLC_NETLIST.splitlines()[1:])}' at {_RLC_FREQUENCY:g} Hz: the R1 current, the "
                     'terminal voltage and current against the closed form with the exact bar admittance (V linear: '
                     f'tolerance {_EXACT:g}), plus the terminal + ground current balance. Run dc: the same model at 0 '
                     'Hz (stationary DC conduction) with V1 DC 1: L1 shorted, C1 open, I = 1 V / (R1 + R_bar), the '
                     'terminal voltage and the DC power V I = joule_loss. Netlist identities without a field (core '
                     'circuit): a K-coupled transformer (harmonic) and E / F / G / H controlled sources (stationary) '
                     'against hand solutions.'),
        specs=lambda: {'rlc': _rlc_spec(), 'dc': _dc_spec()}, check=_check_rlc),
    SelfTestCase(
        name='currents_ac_fem3d_lossy_bar',
        label='Electric currents AC 3D: lossy dielectric bar',
        description=(f'electric_currents_ac on Kuhn tetrahedra of {_BAR_CELL * 1e3:g} mm: a {_BAR_SIZE[0] * 1e3:g} x '
                     f'{_BAR_SIZE[1] * 1e3:g} x {_BAR_SIZE[2] * 1e3:g} mm bar (sigma_dc {_BAR_SIGMA:g} S/m, eps_dc '
                     f'{_BAR_EPS:g}) at {_BAR_FREQUENCY:g} Hz between a terminal on x_lo and a ground on x_hi: '
                     f'quadratic with a voltage drive ({_BAR_VOLTAGE:g} V at {_BAR_PHASE:g} deg), linear with a '
                     f'current drive ({_BAR_CURRENT:g} A, a floating equipotential). The admittance I / V against '
                     '(sigma + j omega eps0 eps) A / L, joule_loss against Re(Y) |V|^2 / 2, electric_energy against C |V|^2 / '
                     '4, the terminal + ground current sum and the terminal power against joule_loss; V is linear, so '
                     f'every check is exact to {_EXACT:g}.'),
        specs=lambda: {run: _bar_spec(*setting) for run, setting in _BAR_RUNS.items()}, check=_check_bar),
    SelfTestCase(
        name='currents_ac_layered_planar',
        label='Electric currents AC 2D: two lossy layers in series',
        description=(f'electric_currents_ac on planar triangles of {_LAYER_ELEMENT * 1e3:g} mm, out-of-plane thickness '
                     f'{_LAYER_THICKNESS * 1e3:g} mm: two layers (sigma_dc, eps_dc) = '
                     f"{_LAYERS['left']} and {_LAYERS['right']} of {_LAYER_X * 1e3:g} mm each between a 1 V terminal "
                     f'(x_lo) and a ground (x_hi) at {_LAYER_FREQUENCY:g} Hz (Maxwell-Wagner): the admittance against '
                     '1 / sum d_k / (Y_k W t), quadratic and linear (linear also on the gpu backend: Automatic cuDSS '
                     'with nvmath-python, skipped without a GPU), plus the current balance and the power identity; '
                     f'exact to {_EXACT:g} (V linear per layer, the interface a mesh line).'),
        specs=lambda: {**{order: _layered_spec(order) for order in ('quadratic', 'linear')},
                       'linear_gpu': _on_gpu(_layered_spec('linear'))},
        check=_check_layered, backends=('cpu', 'gpu')),
    SelfTestCase(
        name='currents_ac_coax_axisymmetric',
        label='Electric currents AC axisymmetric: radial resistor-capacitor',
        description=(f'electric_currents_ac on axisymmetric triangles of {_COAX_ELEMENT * 1e3:g} mm: a 1 V terminal on '
                     f'the core outline r <= {_COAX_INNER * 1e3:g} mm, a lossy shell (sigma_dc {_COAX_SIGMA:g} S/m, '
                     f'eps_dc {_COAX_EPS:g}) to the ground at r = {_COAX_OUTER * 1e3:g} mm, height '
                     f'{_COAX_HEIGHT * 1e3:g} mm, {_COAX_FREQUENCY:g} Hz: the ring admittance against 2 pi h (sigma + '
                     'j omega eps0 eps) / ln(b / a), relative tolerances '
                     f"{_COAX_TOLERANCES['quadratic']:g} (quadratic) and {_COAX_TOLERANCES['linear']:g} (linear); "
                     f'current balance and power identity exact to {_EXACT:g}.'),
        specs=lambda: {order: _coax_spec(order) for order in _COAX_TOLERANCES}, check=_check_coax),
)
