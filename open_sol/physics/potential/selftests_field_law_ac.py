"""Self-tests of a conductivity of |E| in electric_currents_ac (field_law_ac.py) at 50 Hz. Two layers of equal thickness
L in series along x, 'linear' (Y_1 = sigma + j omega eps0 e_1) at the terminal x_lo and 'law' at the ground x_hi, V
linear per layer, so the elements hold the scalar problem of the two layer fields exactly:
    Y_1 E_1 = (c(|E|) + j omega eps0 e_2) E,   (E_1 + E) L + R W Y_1 E_1 = V,
    c(A) = f(n) (J_0 / E_L) (A / E_L)^(n - 1),   f(n) = 2 Gamma(n / 2 + 1) / (sqrt(pi) Gamma((n + 3) / 2)),
R: a resistor before the terminal (one run, by an external circuit), f = 1 at 0 Hz. The amplitude A = |E| follows by
bisection (both sides rise with A), independently of the solver. A layer under the sharp edge of an electrode has no
closed form: converged, currents that sum to zero, power fed in = Joule loss. The factor f(n) by itself against the
quadrature. Specs built fresh, cpu backend; registered by definition_ac."""
import math

from ...core.constants import EPS0, TRIANGLE_MESH
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value, raises
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec
from .selftests_ac import _PHYSICS, _derived, _ground_current, _spec, _terminal

_FREQUENCY = 50.0                        # Hz
_LAYER, _WIDTH, _ELEMENT = 1e-3, 1e-3, 5e-4   # m (1 m out of plane)
_LAW_FIELD = 2000.0                      # V/m: E_L
_VOLTAGE = 5.0                           # V (peak)
_EPS, _LAW_EPS = 5.0, 2.0                # omega eps0 e = 1.4e-8 and 5.6e-9 S/m
_RESISTOR = 1e7                          # Ohm of the circuit run: some tenths of the voltage
# conduction level -> (sigma of the linear layer [S/m], J_0 [A/m^2]): 100 times the displacement current, and as large
_LEVELS = {'conducting': (1e-6, 3e-3), 'mixed': (1e-8, 3e-5)}
# run -> (n, level, discretization, frequency, resistor)
_SERIES_RUNS = {
    'n5_conducting': (5, 'conducting', 'linear', _FREQUENCY, 0.0),
    'n5_mixed': (5, 'mixed', 'quadratic', _FREQUENCY, 0.0),
    'n31_conducting': (31, 'conducting', 'linear', _FREQUENCY, 0.0),
    'n31_mixed': (31, 'mixed', 'linear', _FREQUENCY, 0.0),
    'n31_circuit': (31, 'mixed', 'linear', _FREQUENCY, _RESISTOR),
    'n31_dc': (31, 'conducting', 'linear', 0.0, 0.0),
}
_EXACT = 1e-5                            # relative: the Newton solve stops at 1e-6 (uncalibrated)
_BALANCE = 1e-8                          # one direct linear solve, no Newton tolerance in it (uncalibrated)
_EDGE_SIZE, _EDGE_ELEMENT = 1e-3, 1e-4   # m, square with the electrode in its upper left quarter
_EDGE_VOLTAGE = 1.0                      # V: ~E_L in the layer under the electrode, several times that at its edge
_EDGE_EPS = 4.0
_EDGE_LOSS = 1e-2                        # least power / apparent power: the layer does conduct
_EXPONENTS = (1, 3, 5, 11, 31, 50)
_QUADRATURE = 1e-8                       # 20 Gauss points: ~1e-9 estimated at n = 50 (uncalibrated)


def _factor(exponent) -> float:
    """f(n): fundamental of |sin|^(n - 1) sin."""
    return 2.0 / math.sqrt(math.pi) * math.exp(math.lgamma(0.5 * exponent + 1.0) - math.lgamma(0.5 * exponent + 1.5))


def _power_law(density, exponent) -> str:
    """sigma_dc text of J = J_0 (E / E_L)^n."""
    return f'{density / _LAW_FIELD!r} * (E_abs / {_LAW_FIELD!r}) ** {exponent - 1}'


def _series_spec(run):
    exponent, level, order, frequency, resistor = _SERIES_RUNS[run]
    sigma, density = _LEVELS[level]
    drive = {'drive': 'circuit'} if resistor else {'drive': 'voltage', 'voltage': _VOLTAGE}
    features = [FeatureSpec('drive', 'terminal', ['x_lo'], drive), FeatureSpec('ground', 'ground', ['x_hi'])]
    if resistor:
        features.append(FeatureSpec('circuit', 'external_circuit', [], {
            'netlist': f'* source and resistor\nV1 in 0 AC {_VOLTAGE!r}\nR1 in t {resistor!r}\nX1 t 0 drive'}))
    return _spec(
        f'Self-test: AC currents, conductivity law J ~ E^{exponent} in series ({run})', (2.0 * _LAYER, _WIDTH),
        features,
        MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT),
        [MaterialSpec('linear_material', properties={'sigma_dc': sigma, 'eps_dc': _EPS}, selection=['linear']),
         MaterialSpec('law_material', properties={'sigma_dc': _power_law(density, exponent), 'eps_dc': _LAW_EPS},
                      selection=['law'])],
        geometry=[GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': x0 + _LAYER, 'y1': _WIDTH})
                  for name, x0 in (('linear', 0.0), ('law', _LAYER))],
        settings={'frequency': frequency, 'discretization': order})


def _series_specs():
    return {run: _series_spec(run) for run in _SERIES_RUNS}


def _series_solution(run) -> tuple:
    """(terminal current, joule loss) of the scalar problem, by bisection of |E|."""
    exponent, level, _, frequency, resistor = _SERIES_RUNS[run]
    sigma, density = _LEVELS[level]
    omega = 2.0 * math.pi * frequency
    linear = float32_value(sigma) + 1j * omega * EPS0 * _EPS
    own = 1j * omega * EPS0 * _LAW_EPS
    scale = (_factor(exponent) if frequency else 1.0) * density / _LAW_FIELD
    path = _LAYER / linear + resistor * _WIDTH   # voltage per current density of everything but the law layer

    def conductivity(field):
        return scale * (field / _LAW_FIELD) ** (exponent - 1)

    def share(field):   # V / E
        return (conductivity(field) + own) * path + _LAYER
    low, high = 0.0, _VOLTAGE / _LAYER * 10.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if middle * abs(share(middle)) > _VOLTAGE else (middle, high)
    field = _VOLTAGE / share(0.5 * (low + high))
    current_density = (conductivity(abs(field)) + own) * field
    loss = _LAYER * _WIDTH * (0.5 if frequency else 1.0) * (
        linear.real * abs(current_density / linear) ** 2 + conductivity(abs(field)) * abs(field) ** 2)
    return current_density * _WIDTH, loss


def _add_common(checks, run, results) -> int:
    """Converged, no coupling loop, currents balance, power fed in = joule_loss; returns the Newton iterations."""
    summary = results.summary()
    counters = summary['solvers'][_PHYSICS]['counters']
    checks.add(f'{run}_converged', summary.get('fixed_point') is None and counters['field_law_unconverged'] == 0)
    _, current, power = _terminal(results, 'drive')
    checks.add_error(f'{run}_balance', abs(current + _ground_current(results, 'ground')) / abs(current), _BALANCE)
    checks.add_relative(f'{run}_power', _derived(results, 'joule_loss'), power, _BALANCE)
    return counters['field_law_iterations']


def _check_series(results_by_name):
    checks, iterations = SubChecks(), {}
    for run, results in results_by_name.items():
        iterations[run] = _add_common(checks, run, results)
        expected, loss = _series_solution(run)
        current = _terminal(results, 'drive')[1]
        checks.add_error(f'{run}_current', abs(current - expected) / abs(expected), _EXACT,
                         measured=[current.real, current.imag], expected=[expected.real, expected.imag])
        checks.add_relative(f'{run}_loss', _derived(results, 'joule_loss'), loss, _EXACT)
    return checks.result(newton_iterations=iterations)


def _edge_spec(order):
    """'rod' (upper left quarter, outline at _EDGE_VOLTAGE) on a layer of J ~ E^31 over the full width, in an insulator
    above the grounded y_lo."""
    size = _EDGE_SIZE
    density = _LEVELS['mixed'][1]
    boxes = {'body': (0.0, 0.0, size, size), 'layer': (0.0, 0.3 * size, size, 0.5 * size),
             'rod': (0.0, 0.5 * size, 0.5 * size, size)}
    return _spec(
        f'Self-test: AC currents, conductivity law under an electrode edge ({order})', (size, size),
        [FeatureSpec('drive', 'terminal', ['rod'], {'drive': 'voltage', 'voltage': _EDGE_VOLTAGE}),
         FeatureSpec('ground', 'ground', ['y_lo'])],
        MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=_EDGE_ELEMENT),
        [MaterialSpec('insulator', properties={'eps_dc': _EDGE_EPS}, selection=['body']),
         MaterialSpec('grading', properties={'sigma_dc': _power_law(density, 31), 'eps_dc': _EDGE_EPS},
                      selection=['layer'])],
        geometry=[GeometrySpec(name, 'rectangle', dict(zip(('x0', 'y0', 'x1', 'y1'), box)))
                  for name, box in boxes.items()],
        settings={'frequency': _FREQUENCY, 'discretization': order})


def _edge_specs():
    return {order: _edge_spec(order) for order in ('linear', 'quadratic')}


def _check_edge(results_by_name):
    checks, iterations = SubChecks(), {}
    for run, results in results_by_name.items():
        iterations[run] = _add_common(checks, run, results)
        voltage, current, power = _terminal(results, 'drive')
        checks.add_bound(f'{run}_loss_share', power / (0.5 * abs(voltage * current)), _EDGE_LOSS, at_least=True)
    return checks.result(newton_iterations=iterations)


def _check_describing_function(results_by_name):
    """sigma_eff of J ~ E^n against f(n) sigma(E) and its slope against n - 1; sigma itself at 0 Hz; a law negative
    below the amplitude raises."""
    import numpy as np
    from .field_law import FieldLaw, FieldLaws
    from .field_law_ac import DescribingLaw
    field = np.array([0.5, 1.0, 1.5]) * _LAW_FIELD
    elements = np.arange(field.size)

    def laws_of(evaluate):
        law = DescribingLaw(FieldLaw('law', elements, evaluate))
        return law, FieldLaws([law])
    checks = SubChecks()
    for exponent in _EXPONENTS:
        def power(values, inputs, exponent=exponent):
            return (values / _LAW_FIELD) ** (exponent - 1)
        law, laws = laws_of(power)
        exact = power(field, None)
        checks.add_error(f'n{exponent}', float(np.abs(laws.used_values(field) / (_factor(exponent) * exact)
                                                      - 1.0).max()), _QUADRATURE)
        checks.add_error(f'n{exponent}_slope', float(np.abs(laws.slope(field) - (exponent - 1)).max()), 1e-6)
        law.stationary = True
        checks.add_error(f'n{exponent}_dc', float(np.abs(laws.used_values(field) / exact - 1.0).max()), 1e-14)
    _, laws = laws_of(lambda values, inputs: values - 0.5 * _LAW_FIELD)
    checks.add('negative_law_raises', raises(lambda: laws.used_values(field)))
    return checks.result()


FIELD_LAW_AC_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_ac_field_law_series',
        label='Electric currents AC: strongly field-dependent layer in series, conducting and capacitive',
        description=(f'Two layers of {_LAYER * 1e3:g} mm in series at {_FREQUENCY:g} Hz and {_VOLTAGE:g} V (peak): '
                     f'a linear one against J = J_0 (E / {_LAW_FIELD:g} V/m)^n, n = 5 and 31, each with its '
                     'permittivity, where conduction is about 100 times the displacement current and where both are '
                     'alike; one run fed through a resistor by an external circuit, one at 0 Hz. The two layer fields '
                     'solve one scalar complex equation (bisection of the amplitude, the fundamental of the law in '
                     f'closed form): terminal current and joule_loss within {_EXACT:g}; the electrode currents sum to '
                     f'zero and the power fed in is the Joule loss within {_BALANCE:g}. No coupling loop may run.'),
        specs=_series_specs, check=_check_series),
    SelfTestCase(
        name='currents_ac_field_law_edge',
        label='Electric currents AC: stress-grading layer under the sharp edge of an electrode',
        description=(f'A layer of J ~ E^31 with eps {_EDGE_EPS:g} under an electrode with a sharp corner, in an '
                     f'insulator above a ground ({_FREQUENCY:g} Hz, linear and quadratic elements): every Newton solve '
                     'converges, the electrode currents sum to zero and the power fed in is the Joule loss within '
                     f'{_BALANCE:g}, and the layer does conduct (power factor >= {_EDGE_LOSS:g}).'),
        specs=_edge_specs, check=_check_edge),
    SelfTestCase(
        name='currents_ac_describing_function',
        label='Electric currents AC: fundamental of the current of a power-law conductivity',
        description=('CPU, no run: DescribingLaw, (4 / pi) int_0^(pi/2) sigma(E sin t) sin^2 t dt, of J ~ E^n for n = '
                     f'{", ".join(str(exponent) for exponent in _EXPONENTS)} against 2 Gamma(n / 2 + 1) / (sqrt(pi) '
                     f'Gamma((n + 3) / 2)) sigma(E) (tolerance {_QUADRATURE:g}: 20 Gauss points), its logarithmic '
                     'slope against n - 1, sigma(E) itself at 0 Hz, and a law that is negative within the period '
                     'raises.'),
        specs=lambda: {}, check=_check_describing_function, backends=('cpu',)),
)
