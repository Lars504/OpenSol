"""Self-tests of breakdown_integral in electric_currents_ac and electric_currents_transient (breakdown_time.py), all
against the Townsend integral of a uniform field, K = A p d exp(-B p d / V), and its inception voltage B p d /
ln(A p d / K_crit): an AC plate gap on a few triangles (a conducting plate as start body, a drive phase), a turning
elliptical field given as a formula (no mesh, no run) whose worst phase and line are known, and a transient plate gap
under a PWL voltage of both signs (worst step, latest step, records saved and restored). Specs built fresh; registered
by definition_ac and definition_transient."""
import cmath
import math

from ...core.constants import TRIANGLE_MESH
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, float_list, no_runs
from ...model.spec import DerivedValueSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec
from .selftests_ac import _PHYSICS as _AC, _spec as _ac_spec
from .selftests_transient import _PHYSICS as _TRANSIENT, _spec as _transient_spec

_MM = 1e-3
_GAP, _WIDTH, _PLATE, _ELEMENT = 10.0 * _MM, 4.0 * _MM, 2.0 * _MM, 2.0 * _MM   # m; the potential is linear in the gap
_PRESSURE = 10.0 * 101325.0 / 760.0       # Pa (10 Torr): K = 3.90 at 1000 V, inception at 1740 V
_VOLTAGE = 1000.0                         # V (peak)
_FREQUENCY, _DRIVE_PHASE = 50.0, 30.0     # Hz, deg: the field peaks at -30 deg, i.e. 150 deg (reversed)
_TOLERANCE = 1e-4                         # relative: lines end within ~1e-6 of the gap, K ~4 x as sensitive as E, the
#                                           plate's own field ~omega eps0 / sigma = 3e-9 (uncalibrated)
_PHASE_TOLERANCE = 0.01                   # deg: out of phase by the plate's field only (uncalibrated)
# turning field E(q) = (F cos q, -F / 2 sin q), q = phase - _WORST_PHASE, in a square of side _GAP, one line through its
# centre: length L = _GAP / cos(angle), so at q = 0 |E| = F and L = _GAP. Around it |E| falls as 1 - 3 q^2 / 8 and
# ln(A p L / K_crit) = 2.10 grows by q^2 / 8 only: the smallest margin there, and none lower elsewhere (0.73 of the
# product |E| ln(A p L / K_crit) where the line meets the corner, 0.5 at q = 90 deg)
_WORST_PHASE = 37.0                       # deg, between two scan phases (15 deg apart)
_FIELD = _VOLTAGE / _GAP                  # V/m
_TURNING = {'phase': 1.0,                 # deg: refined to ~0.5 deg
            'k_max': 1e-3, 'margin': 3e-4, 'inception_voltage': 3e-4}   # relative: 1.2 and 0.3 x (0.5 deg)^2 = 1e-4 and
#                                           3e-5, and the line ends (uncalibrated)
_STEP = 1e-3                              # s
_LEVELS = (0.3, 0.6, -1.0, 0.0)           # x _VOLTAGE at the end of each step
_SERIES_TOLERANCE = 2e-4                  # as _TOLERANCE, K at 0.3 _VOLTAGE 12 x as sensitive as E (uncalibrated)


def _k(voltage) -> float:
    """K of the gap at a voltage of either sign (0 without one)."""
    from ...core.field_lines import AIR_TOWNSEND_A, AIR_TOWNSEND_B
    product = _PRESSURE * _GAP
    return AIR_TOWNSEND_A * product * math.exp(-AIR_TOWNSEND_B * product / abs(voltage)) if voltage else 0.0


def _inception_voltage() -> float:
    from ...core.field_lines import AIR_TOWNSEND_A, AIR_TOWNSEND_B, MEEK_CRITICAL_K
    product = _PRESSURE * _GAP
    return AIR_TOWNSEND_B * product / math.log(AIR_TOWNSEND_A * product / MEEK_CRITICAL_K)


def _expected() -> dict:
    return {'k_max': _k(_VOLTAGE), 'margin': _inception_voltage() / _VOLTAGE,
            'inception_voltage': _inception_voltage()}


def _phase_error(phase, expected) -> float:
    """Distance [deg] of two phases modulo 180 deg."""
    return abs((float(phase) - expected + 90.0) % 180.0 - 90.0)


def _mesh():
    return MeshSpec(name='mesh', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)


# ---- currents_ac_breakdown ----
def _ac_gap_spec():
    """A conducting plate on the grounded side y_lo, gas above it up to the terminal y_hi."""
    height = _PLATE + _GAP
    spec = _ac_spec(
        'Self-test: AC currents, breakdown integral of a plate gap', (_WIDTH, height),
        [FeatureSpec('drive', 'terminal', ['y_hi'], {'drive': 'voltage', 'voltage': _VOLTAGE, 'phase': _DRIVE_PHASE}),
         FeatureSpec('ground', 'ground', ['y_lo']),
         FeatureSpec('gap', 'breakdown_integral', ['plate'], {'n_lines': 2, 'pressure': _PRESSURE})],
        _mesh(), [MaterialSpec('metal', properties={'sigma_dc': 1.0, 'eps_dc': 1.0}, selection=['plate']),
                  MaterialSpec('gas', properties={'sigma_dc': 0.0, 'eps_dc': 1.0}, selection=['space'])],
        geometry=[GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _WIDTH, 'y1': _PLATE}),
                  GeometrySpec('space', 'rectangle', {'x0': 0.0, 'y0': _PLATE, 'x1': _WIDTH, 'y1': height})],
        settings={'frequency': _FREQUENCY, 'discretization': 'linear'})
    spec.derived_values.extend(DerivedValueSpec(name, f'{_AC}_gap_{name}', operation='expression')
                               for name in ('k_max', 'margin', 'inception_voltage', 'phase'))
    return spec


def _check_ac(results_by_name):
    results = results_by_name['gap']
    derived = results.summary()['derived']
    checks = SubChecks()
    for name, expected in _expected().items():
        checks.add_relative(name, derived[name], expected, _TOLERANCE)
    checks.add_error('phase', _phase_error(derived['phase'], -_DRIVE_PHASE), _PHASE_TOLERANCE)
    evaluated = len(results.result(_AC, 'gap')['scan_phase'])
    checks.add('one_evaluation', evaluated == 1, value=evaluated)
    return checks.result()


# ---- currents_ac_breakdown_turning ----
def _check_turning(results_by_name):
    """ACBreakdown.worst_phase of the elliptical field, given to it as samplers; then the same field without its second
    component (it swings in phase: one evaluation at the amplitude)."""
    import numpy as np
    from ...model.schema import resolve_values
    from .breakdown import gas_model
    from .breakdown_time import AC_PARAMS, ACBreakdown

    class UniformField:
        """FieldSampler of one vector inside the square of side _GAP."""
        dimensions = 2

        def __init__(self, vector):
            self.vector = vector

        def __call__(self, points):
            inside = ((points >= 0.0) & (points <= _GAP)).all(axis=1)
            return np.where(inside[:, None], self.vector, 0.0), inside

    values = resolve_values(AC_PARAMS, {'seeds': 'segment', 'n_lines': 1, 'pressure': _PRESSURE}, {})
    centre = np.full((1, 2), 0.5 * _GAP)
    feature = ACBreakdown('gap', TRIANGLE_MESH, None, centre, None, values, gas_model(values, {}),
                          math.sqrt(2.0) * _GAP, None)
    turn = cmath.exp(-1j * math.radians(_WORST_PHASE))
    checks = SubChecks()
    for run, second, most in (('turning', 0.5j, int(values['n_phases']) + 4), ('swinging', 0.0, 1)):
        phasor = _FIELD * turn * np.array([1.0, second])
        found = feature.worst_phase(lambda phase: UniformField((phasor * np.exp(1j * phase)).real), phasor[None, :],
                                    _VOLTAGE)
        checks.add_error(f'{run}_phase', _phase_error(found.phase, _WORST_PHASE), _TURNING['phase'])
        checks.add(f'{run}_evaluations', 1 <= len(found.rows) <= most, value=len(found.rows))
        for name, expected in _expected().items():
            checks.add_relative(f'{run}_{name}', getattr(found.report, name), expected, _TURNING[name])
    return checks.result()


# ---- currents_transient_breakdown ----
def _transient_gap_spec():
    """Gas between the terminal y_hi (PWL voltage, straight between the ends of the steps) and the ground y_lo; the
    lines start on a segment across the middle."""
    middle = 0.5 * _GAP
    points = ' '.join(f'{(index + 1) * _STEP:.17g} {level:g}' for index, level in enumerate(_LEVELS))
    spec = _transient_spec(
        'Self-test: transient currents, breakdown integral of a plate gap', (_WIDTH, _GAP),
        [FeatureSpec('drive', 'terminal', ['y_hi'], {'drive': 'voltage', 'voltage': _VOLTAGE,
                                                     'waveform': f'PWL(0 0 {points})'}),
         FeatureSpec('ground', 'ground', ['y_lo']),
         FeatureSpec('gap', 'breakdown_integral', [], {
             'seeds': 'segment', 'n_lines': 2, 'start_x': 0.25 * _WIDTH, 'start_y': middle, 'end_x': 0.75 * _WIDTH,
             'end_y': middle, 'pressure': _PRESSURE})],
        _mesh(), [MaterialSpec('gas', properties={'sigma_dc': 0.0, 'eps_dc': 1.0}, selection=['space'])],
        [GeometrySpec('space', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _WIDTH, 'y1': _GAP})],
        {'time_step': _STEP, 'time_scheme': 'backward_euler', 'discretization': 'linear'}, len(_LEVELS) * _STEP)
    spec.derived_values.extend(DerivedValueSpec(name, f'{_TRANSIENT}_gap_{name}', operation='expression')
                               for name in ('k_max', 'margin', 'worst_time', 'k_latest'))
    return spec


def _check_records(checks) -> None:
    """The records alone (no field): a state restored into a cleared recorder continues to the same worst step."""
    from types import SimpleNamespace
    from ...model.schema import resolve_values
    from .breakdown_time import TRANSIENT_PARAMS, TransientBreakdown

    class Recorder(TransientBreakdown):
        def _evaluate(self, solver):
            return SimpleNamespace(k_max=1.0 / solver.margin, margin=solver.margin)

    recorder = Recorder('gap', TRIANGLE_MESH, None, None, None, resolve_values(TRANSIENT_PARAMS, {'every_n_steps': 2},
                                                                               {}), None, 1.0, None)

    def run(first, last):
        for step in range(first, last):
            recorder.record(SimpleNamespace(time=float(step), margin=margins[step], n_solves=1))
        return recorder.feature_scalars(SimpleNamespace(n_solves=1))
    margins = (9.0, 5.0, 1.0, 3.0, 2.0, 2.0, 4.0, 6.0)   # recorded: every second one, 5, 3, 2, 6
    run(0, 4)
    state = recorder.recorder_state()
    whole = run(4, 8)
    recorder.clear()
    recorder.restore_recorder(state)
    continued = run(4, 8)
    checks.add('restored_records', whole == continued and whole['gap_margin'] == 2.0 and whole['gap_worst_time'] == 5.0
               and whole['gap_margin_latest'] == 6.0, value=continued)


def _check_transient(results_by_name):
    results = results_by_name['gap']
    derived = results.summary()['derived']
    checks = SubChecks()
    expected = _expected()
    for name in ('k_max', 'margin'):
        checks.add_relative(name, derived[name], expected[name], _TOLERANCE)
    checks.add_error('worst_time', abs(float(derived['worst_time']) / (3.0 * _STEP) - 1.0), 1e-9)
    checks.add_error('k_latest', abs(float(derived['k_latest'])), 1e-12)   # no voltage at the end
    result = results.result(_TRANSIENT, 'gap')
    series = {name: float_list(values) for name, values in result['series'].items()}
    checks.add('evaluated_steps', len(result['x']) == len(_LEVELS), value=len(result['x']))
    inception = _inception_voltage()
    for index, level in enumerate(_LEVELS[:-1]):
        voltage = level * _VOLTAGE
        checks.add_relative(f'k_step_{index + 1}', series['k_max'][index], _k(voltage), _SERIES_TOLERANCE)
        checks.add_relative(f'fraction_step_{index + 1}', series['inception_fraction'][index],
                            abs(voltage) / inception, _TOLERANCE)
    _check_records(checks)
    return checks.result()


BREAKDOWN_AC_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_ac_breakdown', label='Electric currents, AC: breakdown integral of a plate gap',
        description=(f'breakdown_integral in electric_currents_ac: a {_GAP / _MM:g} mm air gap at 10 Torr above a '
                     f'conducting plate (the start body) on {_ELEMENT / _MM:g} mm linear triangles, {_FREQUENCY:g} Hz, '
                     f'{_VOLTAGE:g} V peak at a phase of {_DRIVE_PHASE:g} deg. The field swings in phase: one '
                     'evaluation at phase -30 deg = 150 deg with K = A p d exp(-B p d / V_peak), margin and inception '
                     f'voltage B p d / ln(A p d / K_crit) (1740 V peak); relative tolerance {_TOLERANCE:g} '
                     '(uncalibrated). error = failed sub-checks.'),
        specs=lambda: {'gap': _ac_gap_spec()}, check=_check_ac),
    SelfTestCase(
        name='currents_ac_breakdown_turning', label='Electric currents, AC: worst phase of a turning field',
        description=('The phase search of the AC breakdown_integral on a formula field (no mesh, no run): a uniform '
                     'field whose tip follows an ellipse of ratio 2 : 1 in a square, one line through the centre. The '
                     f'smallest margin is where the field is largest and along x, at {_WORST_PHASE:g} deg between two '
                     'scan phases, with K, margin and inception voltage of the plate gap; at most n_phases + 4 '
                     'evaluations. Without the second component the field swings in phase: one evaluation. '
                     'Tolerances (uncalibrated): 1 deg, K 1e-3, margin 3e-4. error = failed sub-checks.'),
        specs=no_runs, check=_check_turning),
)

BREAKDOWN_TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_transient_breakdown', label='Electric currents, transient: breakdown integral over a run',
        description=(f'breakdown_integral in electric_currents_transient: a {_GAP / _MM:g} mm air gap at 10 Torr on '
                     f'{_ELEMENT / _MM:g} mm linear triangles, four backward-Euler steps of a PWL voltage reaching '
                     f'0.3, 0.6, -1 and 0 x {_VOLTAGE:g} V, the lines from a segment across the middle: K(t) = A p d '
                     'exp(-B p d / |V(t)|) and the field fraction |V(t)| / 1740 V of every step, the worst step (the '
                     'third, reversed voltage) with its time, K = 0 at the end. The records alone, every second step: '
                     'saved, cleared, restored and continued to the same worst step. Relative tolerance '
                     f'{_TOLERANCE:g} (K of the steps {_SERIES_TOLERANCE:g}), uncalibrated. error = failed '
                     'sub-checks.'),
        specs=lambda: {'gap': _transient_gap_spec()}, check=_check_transient),
)
