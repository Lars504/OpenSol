"""Self-tests of the post-processing calculus of model.analytic on synthetic 1D results (CPU, no model run): derived-curve
gradient / cumtrapz and references, windowed reductions, fits (two-term, Richardson), far field, harmonic probe record;
plus derived values of operation 'expression' over earlier ones (a 1D heat slab sweep on the CPU). Also the complex
intermediates and complex Bessel functions of model.expressions (expressions_complex), and the closed-form checks of
the quantum package (quantum_*, run from quantum.selftests), of the circuit package (circuit_*, run from
circuit.selftests and circuit.selftests_lle; sparameter_format and circuit_sparameter_network from
circuit.selftests_sparameter_network), of the thin-film solver (thin_film_*, run from thin_film.selftests), of
the quantum wells (quantum_well_*, run from quantum_well.selftests), of the dispersive library materials
(library_dispersive_materials, run from materials.selftests), of the laser package (laser_*, run from
laser.selftests), of the optical link package (photonic_link_*, run from photonic_link.selftests,
selftests_verilog_a and selftests_travelling_wave), of the photonic circuits (photonic_circuit_*, run from
photonic_circuit.selftests, selftests_variation, selftests_temperature and selftests_feedback), of the circuit view of
the GUI (web_circuit_*, run from web.selftests) and of the electrical circuit engine of core (mna_*, run from
core.selftests_circuit) and of its superconducting film formulas (superconducting_film, run from
core.selftests_superconducting_film)."""
import copy
import math
import warnings

import numpy as np

from .schema import STATIONARY_STUDY, SelfTestCase
from .selftest_helpers import SubChecks, cpu_defaults
from .spec import (AnalyticCurveSpec, DerivedCurveSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec,
                   MaterialSpec, MeshSpec, ModelSpec, ParameterSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec,
                   SweepSpec)

_SINE_X = np.linspace(0.0, 2.0, 401)                 # abscissa of the sine curve (h = 5e-3)
_CALCULUS_RTOL = 1e-4                                # second-order gradient / trapezoid at h = 5e-3: ~1e-5
_LINE_CENTER, _LINE_FWHM, _LINE_OFFSET = 1550e-9, 2e-9, 0.1   # Lorentzian line [m], [m], [1]
_LINE_X = np.linspace(1540e-9, 1560e-9, 401)         # 0.05 nm samples
_FIT_RTOL = 1e-6                                     # exact model functions: round-off only
_FWHM_RTOL = 2e-3                                    # linear half-height crossings on 0.05 nm samples
_BEAM_WIDTH = 0.2                                    # rad, full width at half maximum of the Gaussian far-field beam
_BEAM_ANGLES = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
_BEAM_RTOL = 1e-2                                    # 1 degree samples
# two_exp_fit: A exp(-kappa y) + B exp(kappa (y - L)) over a barrier of length L, fitted inside 15 um margins
_BARRIER_Y = np.linspace(0.0, 150e-6, 301)           # 0.5 um samples [m]
_BARRIER_LENGTH, _BARRIER_MARGIN = 150e-6, 15e-6
_BARRIER_DECAY, _BARRIER_A, _BARRIER_B = 27.3e-6, 1.0, 0.05   # 1 / kappa [m], amplitudes [1]
# two_wave_fit: A_f exp(-j beta y) + A_b exp(+j beta y) over about one guided wavelength
_GUIDE_Y = np.linspace(0.0, 400e-6, 201)             # 2 um samples [m]
_GUIDE_WAVELENGTH = 370e-6                           # 2 pi / beta [m]
_GUIDE_FORWARD, _GUIDE_BACKWARD = 1.3 * np.exp(0.3j), 0.2 * np.exp(-1.1j)
_PROBE_FREQUENCIES = np.linspace(1.0e6, 2.0e6, 101)  # Hz: a two-wave phasor along the frequency abscissa
_PROBE_PERIOD = 0.7e6                                # Hz, 2 pi / beta of that phasor
_TWO_TERM_RTOL = 1e-6                                # exact model functions: scan + golden-section refinement
# richardson: v(h) = 2 + 3 h^2 (step sizes) and v(N) = 5 - 4 N^-1.5 (cell counts, swept out of order)
_STEP_SIZES = np.array([0.4, 0.2, 0.1])
_CELL_COUNTS = (40.0, 10.0, 80.0, 20.0)
_RICHARDSON_RTOL = 1e-8
# multi_lorentz_fit: three partly overlapping Lorentzian lines [m] on an offset (0.01 nm samples)
_PEAKS_X = np.linspace(1545e-9, 1556e-9, 1101)
_PEAK_CENTERS, _PEAK_FWHMS = (1549.0e-9, 1550.0e-9, 1551.5e-9), (0.8e-9, 1.0e-9, 0.6e-9)
_PEAK_AMPLITUDES, _PEAKS_OFFSET = (1.0, 0.7, 0.5), 0.1
# pole_fit: two complex poles nu = f0 (1 + j / (2 Q)) with residues [Hz] on a linear complex background (6.5 Hz samples)
_POLE_FREQUENCIES = np.linspace(0.995e6, 1.008e6, 2001)
_POLE_CENTERS, _POLE_QS = (1.000e6, 1.003e6), (2000.0, 5000.0)
_POLE_RESIDUES = (250.0 * np.exp(0.4j), 60.0 * np.exp(-1.2j))
_CENTER_RTOL, _POLE_Q_RTOL = 1e-6, 1e-3


def _xy(x, **series):
    return {'kind': 'xy', 'x': np.asarray(x), 'x_label': 'x', 'x_unit': '1', 'y_label': '',
            'series': {name: np.asarray(values) for name, values in series.items()},
            'series_units': dict.fromkeys(series, '1')}


def _results():
    """Synthetic 1D results by 'physics.feature' key."""
    wrapped = np.angle(np.exp(1j * _BEAM_ANGLES))   # in (-pi, pi]: a beam centred on 0 rad
    beam = np.exp(-4.0 * math.log(2.0) * (wrapped / _BEAM_WIDTH) ** 2)
    line = _LINE_OFFSET + 1.0 / (1.0 + (2.0 * (_LINE_X - _LINE_CENTER) / _LINE_FWHM) ** 2)
    short_x = np.linspace(0.5, 1.5, 101)
    return {'p.sine': _xy(_SINE_X, s=np.sin(_SINE_X)),
            'p.short': _xy(short_x, z=short_x),
            'p.poly': _xy(_SINE_X, q=3.0 - 2.0 * _SINE_X + 0.5 * _SINE_X ** 2, e=2.0 * np.exp(-3.0 * _SINE_X)),
            'p.line': _xy(_LINE_X, T=line),
            'p.ff': {'kind': 'far_field', 'angles': _BEAM_ANGLES, 'power': beam[None, :],
                     'wavelength': np.array([1.55e-6]), 'frequency': np.array([2.998e8 / 1.55e-6]), 'unit': 'a.u.'}}


def _check_analytic_calculus(results_by_name):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    from .analytic import curve_functions, derived_curve_plots, derived_curve_result, result_value

    results = _results()
    checks = SubChecks()
    add = checks.add_relative

    curves = [DerivedCurveSpec('slope', 'gradient(s)', {'s': 'p.sine:s'}, reference='cos(x)', tolerance=1e-3),
              DerivedCurveSpec('area', 'cumtrapz(s)', {'s': 'p.sine:s'}, reference='1 - cos(x)'),
              DerivedCurveSpec('overlap', 'cumtrapz(z)', {'s': 'p.sine:s', 'z': 'p.short:z'}, plot='overlap')]
    plots = {plot: (xy, errors) for plot, xy, errors in derived_curve_plots(curves, results.get, {})}
    for name in ('slope', 'area'):
        xy, errors = plots[name]
        record = xy['curve_error'][name] if xy is not None else {'max': math.nan}
        checks[f'{name}_curve_error'] = {'passed': bool(record['max'] <= _CALCULUS_RTOL), 'value': record,
                                         'errors': errors}
    overlap = derived_curve_result(curves[2], results.get, {})
    values = overlap['series']['overlap']
    inside = np.isfinite(values)
    first_x, last_x = float(overlap['x'][inside][0]), float(overlap['x'][inside][-1])
    add('cumtrapz_over_overlap', values[inside][-1], 0.5 * (last_x ** 2 - first_x ** 2), 1e-9)   # linear: exact
    add('cumtrapz_overlap_start', first_x, 0.5, 0.0101)   # the first curve point at or above 0.5 (h = 5e-3)
    gap_functions = curve_functions(np.arange(5.0))   # an inner NaN gap is never bridged
    gap_y = np.array([0.0, 1.0, math.nan, 3.0, 4.0])
    gap_area, gap_slope = gap_functions['cumtrapz'](gap_y), gap_functions['gradient'](gap_y)
    checks['calculus_nan_gap'] = {
        'passed': bool(np.allclose(gap_area[:2], [0.0, 0.5]) and np.all(np.isnan(gap_area[2:]))
                       and np.allclose(gap_slope[[0, 1, 3, 4]], 1.0) and np.isnan(gap_slope[2])),
        'value': {'cumtrapz': gap_area.tolist(), 'gradient': gap_slope.tolist()}}

    def derived(source, expression, operation, **options):
        return result_value(results[source], DerivedValueSpec('v', expression, operation=operation, source=source,
                                                              **options), {})

    add('windowed_integral', derived('p.short', 'z', 'integral', window=[0.75, 1.25]), 0.5, 1e-12)
    add('windowed_max', derived('p.poly', 'q', 'max', window=[0.5, 1.0]), 3.0 - 1.0 + 0.125, 1e-12)
    add('polyfit_c2', derived('p.poly', 'q', 'polyfit', fit='c2', degree=2), 0.5, _FIT_RTOL)
    add('polyfit_c0', derived('p.poly', 'q', 'polyfit', fit='c0', degree=2), 3.0, _FIT_RTOL)
    add('exp_fit_rate', derived('p.poly', 'e', 'exp_fit', fit='rate'), -3.0, _FIT_RTOL)
    add('exp_fit_amplitude', derived('p.poly', 'e', 'exp_fit', fit='amplitude'), 2.0, _FIT_RTOL)
    add('lorentz_center', derived('p.line', 'T', 'lorentz_fit', fit='center'), _LINE_CENTER, _FIT_RTOL)
    add('lorentz_fwhm', derived('p.line', 'T', 'lorentz_fit', fit='fwhm'), _LINE_FWHM, _FIT_RTOL)
    add('lorentz_offset', derived('p.line', 'T', 'lorentz_fit', fit='offset'), _LINE_OFFSET, _FIT_RTOL)
    add('lorentz_q', derived('p.line', 'T', 'lorentz_fit', fit='q'), _LINE_CENTER / _LINE_FWHM, _FIT_RTOL)
    add('fwhm_of_line', derived('p.line', f'T - {_LINE_OFFSET!r}', 'fwhm'), _LINE_FWHM, _FWHM_RTOL)
    add('argmax_of_line', derived('p.line', 'T', 'argmax'), _LINE_CENTER, 1e-6)
    peak_angle = derived('p.ff', 'power', 'argmax')
    add('far_field_argmax_wraps', min(peak_angle, 2.0 * math.pi - peak_angle) + 1.0, 1.0, 1e-9)
    add('far_field_fwhm_wraps', derived('p.ff', 'power', 'fwhm'), _BEAM_WIDTH, _BEAM_RTOL)
    add('far_field_at_negative_angle', derived('p.ff', 'power_norm', 'at', at=-0.1),
        math.exp(-4.0 * math.log(2.0) * (0.1 / _BEAM_WIDTH) ** 2), _BEAM_RTOL)
    add('far_field_window_across_zero', derived('p.ff', 'power', 'integral', window=[-0.5, 0.5]),
        _BEAM_WIDTH * math.sqrt(math.pi / (4.0 * math.log(2.0))), 1e-4)
    _add_table_checks(checks)
    _add_level_checks(checks)
    _add_tolerance_checks(checks)
    _add_unavailable_checks(checks)
    _add_varied_checks(checks)
    _add_across_checks(checks)
    return checks.result()


def _add_table_checks(checks):
    """Reading a column in the row where another is largest / smallest, and the bands of a sweep of two tables: joined
    by number, one rigid mode at the first value (band 1 at 0 Hz, not listed)."""
    from .analytic import complete_band_gaps, result_value, sweep_table_xy

    def table(rigid, *rows):
        return {'kind': 'table', 'columns': ['frequency', 'g0', 'band'], 'units': ['Hz', 'Hz', '1'],
                'rigid_modes': rigid, 'rows': [list(row) for row in rows]}
    tables = [table(1, (5.0, 1.0, 3), (2.0, -4.0, 2)), table(0, (4.5, math.nan, 3), (3.0, 2.0, 2), (1.0, -1.0, 1))]

    def read(source, operation, by, **options):
        return result_value(source, DerivedValueSpec('v', 'frequency', operation=operation, source='p.modes', by=by,
                                                     **options), {})
    values = [read(tables[0], 'at_max', 'abs(g0)'), read(tables[0], 'at_max', 'g0'), read(tables[1], 'at_max', 'g0'),
              read(tables[1], 'at_min', 'g0'), read(tables[1], 'at_min', 'g0', window=[0, 1])]
    checks.add('value_in_the_best_row', values == [2.0, 5.0, 3.0, 1.0, 3.0], values)
    bands = sweep_table_xy('k', [0.0, 1.0], tables, 'frequency')['series']
    expected = {'frequency_1': [math.nan, 1.0], 'frequency_2': [2.0, 3.0], 'frequency_3': [5.0, 4.5]}
    checks.add('bands_joined_by_number', list(bands) == list(expected) and np.array_equal(
        np.array(list(bands.values())), list(expected.values()), equal_nan=True),
               {name: list(band) for name, band in bands.items()})
    gaps = [(gap['below_band'], gap['from'], gap['to']) for gap in complete_band_gaps(tables)]
    checks.add('complete_gaps', gaps == [(1, 1.0, 2.0), (2, 3.0, 4.5)], gaps)


def _add_level_checks(checks):
    """Where a curve first rises / falls to a level: linear between the samples, over a gap of NaN, inside a window;
    a start past the level warns, a level never reached is an error that names the value that came closest."""
    from .analytic import result_value

    history = {'kind': 'timeseries', 't': np.array([0.0, 1.0, 2.0, 3.0, 5.0, 6.0]),
               'values': np.array([1.0, 3.0, 2.0, math.nan, 5.0, 0.0])}
    told = []

    def reached(operation, level, expression='values', **options):
        derived = DerivedValueSpec('v', expression, operation=operation, source='p.probe', level=level, **options)
        return result_value(history, derived, {'limit': 2.0}, told.append)
    values = [reached('rises_to', 'limit'), reached('rises_to', 4.0), reached('falls_to', 0.5, window=[1.0, 6.0]),
              reached('falls_to', -4.5, '-values')]
    checks.add('level_reached', bool(np.allclose(values, [0.5, 4.0, 5.9, 4.5], atol=1e-12)) and not told, values)
    checks.add('level_passed_at_the_start', reached('falls_to', 2.0) == 0.0 and len(told) == 1, list(told))
    checks.add_raises('level_not_reached', lambda: reached('rises_to', 9.0))


def _add_tolerance_checks(checks):
    """The warning of a run that misses its references (reference_check), on summaries: a missed, a met and an absent
    value, one without a tolerance, curves, a parameter study, a cancelled run."""
    from .reference_check import missed_tolerance_warning
    spec = ModelSpec(
        derived_values=[DerivedValueSpec(name, '1', reference=reference, tolerance=tolerance) for
                        name, reference, tolerance in (('far', 2.0, 0.1), ('near', 2.0, 0.1), ('lost', 0.0, 0.1),
                                                       ('free', 2.0, None))],
        analytic_curves=[AnalyticCurveSpec('fit', 'p.a', 'x', tolerance=0.1),
                         AnalyticCurveSpec('bins', 'p.a', 'x', series='fft', tolerance=0.1)])
    summary = {'status': 'completed', 'derived': {'far': 540.0, 'near': 2.1, 'lost': math.nan, 'free': 9.0},
               'derived_reference': {'far': 2.0, 'near': 2.0, 'lost': 0.0, 'free': 2.0},
               'derived_error': {'far': 269.0, 'near': 0.05, 'lost': math.nan, 'free': 3.5},
               'curve_error': {'fit': {'max': 0.3, 'rms': 0.05, 'n_points': 9}}}
    text = missed_tolerance_warning(spec, summary) or ''
    checks.add('missed_named', text.startswith('3 results miss')
               and "'far' is 540, reference 2, relative error 269" in text and "'lost' has no value" in text and "'fit': largest error 0.3" in text
               and not any(f"'{name}'" in text for name in ('near', 'free', 'bins')), text)
    table = {'label': ['a', 'b', 'c'], 'derived': {'far': [2.0, 3.0, math.nan]}, 'reference': {'far': 3 * [2.0]},
             'error': {'far': [0.0, 0.5, math.nan]}}
    spec.derived_values, spec.analytic_curves = spec.derived_values[:1], []
    spec.derived_values[0].unit = 'W/m'
    text = missed_tolerance_warning(spec, {**summary, 'parameter_study': {'table': table}}) or ''
    checks.add('worst_run_named', "'far' is 3 W/m in run 'b', reference 2 W/m" in text and '2 missed in 3 runs (1 without a value)' in text,
               text)
    checks.add('silent', missed_tolerance_warning(spec, {**summary, 'status': 'cancelled'}) is None
               and missed_tolerance_warning(spec, {**summary, 'derived_error': {'far': 0.1}}) is None)


def _add_unavailable_checks(checks):
    """A parameter without a value that only references read (reference_parameters) is left out and misses no tolerance;
    read by the model as well it is an error."""
    from .expressions import ExpressionError
    from .reference_check import NO_REFERENCE, comparison_entries, missed_tolerance_warning
    from .reference_parameters import model_parameters
    spec = ModelSpec(parameters=[ParameterSpec('load', '1.2'), ParameterSpec('angle', 'acos(load)'),
                                 ParameterSpec('closed_form', '2*angle'), ParameterSpec('size', '3*load')],
                     derived_values=[DerivedValueSpec('tilt', '1', reference='closed_form', tolerance=0.1)])
    told = {}
    values = model_parameters(spec, unavailable=told)
    checks.add('left_out', sorted(values) == ['load', 'size'] and sorted(told) == ['angle', 'closed_form'], told)
    checks.add('there_at_another_value', abs(model_parameters(spec, changed={'load': 0.5})['angle'] - math.pi / 3) < 1e-12)
    spec.derived_values[0].expression = 'size + angle'
    checks.add_raises('read_by_the_model', lambda: model_parameters(spec), ExpressionError)
    summary = {'status': 'completed', 'derived': {'tilt': 1.0}, 'derived_reference': {'tilt': math.nan},
               'derived_error': {'tilt': math.nan}}
    table = {'label': ['a', 'b'], 'derived': {'tilt': [1.0, 2.1]}, 'reference': {'tilt': [math.nan, 2.0]},
             'error': {'tilt': [math.nan, 0.05]}}
    runs = {**summary, 'parameter_study': {'table': table}}
    single, several = (comparison_entries(spec, record)[0][0] for record in (summary, runs))
    checks.add('no_miss', single['flags'] == [NO_REFERENCE] and several['flags'] == [] and several['unavailable'] == [0]
               and several['error'] == 0.05 and missed_tolerance_warning(spec, summary) is None
               and missed_tolerance_warning(spec, runs) is None, [single, several])


def _add_across_checks(checks):
    """Values across a sweep of ln I = V / (n V_T), n = 1.6, V_T = 1/40: the voltage of a level, n from the slope and a
    value of these two; then with the point at 0.5 V failed: the level stays, no slope reaches across the gap."""
    from .across_sweep import across_sweep
    voltages = [0.0, 0.25, 0.5, 0.75, 1.0]
    spec = ModelSpec(
        parameters=[ParameterSpec('V', 0.0), ParameterSpec('V_T', 0.025)],
        derived_curves=[DerivedCurveSpec('slope', '1/(V_T*gradient(l))', {'l': 'sweep:ln_I'})],
        derived_values=[DerivedValueSpec('ln_I', 'current', operation='last', source='p.contact'),
                        DerivedValueSpec('V_on', 'ln_I', operation='rises_to', level=10.0, source='sweep'),
                        DerivedValueSpec('n', 'slope', operation='at', at=0.5, source='slope', reference=1.6),
                        DerivedValueSpec('both', 'n*V_on', operation='expression')],
        study=StudySpec(type=STATIONARY_STUDY, sweep=SweepSpec('V', voltages)))
    checks.add('across_which', [value.name for value in spec.across_values()] == ['V_on', 'n', 'both'])
    table = {'parameter': 'V', 'values': voltages, 'derived': {'ln_I': [25.0 * value for value in voltages]},
             'failed': [], 'converged': [True] * 5}
    record, texts = across_sweep(spec, table, 5)
    for name, expected in (('V_on', 0.4), ('n', 1.6), ('both', 0.64)):
        checks.add_relative(f'across_{name}', record['derived'][name], expected, 1e-9)
    checks.add('across_quiet', not texts and not record['left_out'] and record['error']['n'] < 1e-9, texts)
    table['derived']['ln_I'][2] = math.nan
    table.update(failed=[{'index': 2, 'message': 'no convergence'}], converged=[True, True, None, True, True])
    record, texts = across_sweep(spec, table, 5)
    checks.add_relative('across_gap_level', record['derived']['V_on'], 0.4, 1e-9)
    checks.add('across_gap_told', math.isnan(record['derived']['n']) and [
        point['index'] for point in record['left_out']] == [2] and 'leave out 1 of its 5' in ' '.join(texts), texts)


def _add_varied_checks(checks):
    """varied_values: a load of 0 in the model does nothing only where no value of the study changes it."""
    from types import SimpleNamespace

    from .spec import ParameterStudySpec, VariedParameterSpec
    from .varied_values import stays_equal, stays_idle
    spec = ModelSpec(parameters=[ParameterSpec('g', 0.0), ParameterSpec('other', 1.0)])
    vctx, load = SimpleNamespace(spec=spec, parameters={'g': 0.0, 'other': 1.0}), {'a_x': '9.81*g', 'a_y': 0.0}

    def found(**study):
        spec.study = StudySpec(**study)
        return stays_idle(vctx, load, ('a_x', 'a_y')), stays_equal(vctx, load, ('a_x', 'a_y'))

    def chosen(method, **options):
        return ParameterStudySpec(parameters=[VariedParameterSpec('g', **options)], method=method)
    cases = [found(), found(sweep=SweepSpec('other', values=[1.0, 2.0])), found(sweep=SweepSpec('g', values=[0.0])),
             found(sweep=SweepSpec('g', values=[0.0, 2.0])), found(parameter_study=chosen('grid', values=[0.0, 3.0])),
             found(parameter_study=chosen('monte_carlo', spread=0.1))]
    checks.add('idle_at_every_value', cases == 3 * [(True, True)] + 3 * [(False, False)], cases)


def _two_wave(y, period, forward, backward):
    """Complex two-wave phasor A_f exp(-j beta y) + A_b exp(+j beta y), beta = 2 pi / period."""
    beta = 2.0 * math.pi / period
    return forward * np.exp(-1j * beta * y) + backward * np.exp(1j * beta * y)


def _check_two_term_fits(results_by_name):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    from ..core.harmonic_probe import HarmonicProbeRecord, harmonic_probe_result
    from .analytic import result_value, sweep_derived_xy, sweep_richardson

    checks = SubChecks()
    add, add_raises = checks.add_relative, checks.add_raises

    kappa = 1.0 / _BARRIER_DECAY
    barrier = (_BARRIER_A * np.exp(-kappa * _BARRIER_Y)
               + _BARRIER_B * np.exp(kappa * (_BARRIER_Y - _BARRIER_LENGTH)))
    guide = _two_wave(_GUIDE_Y, _GUIDE_WAVELENGTH, _GUIDE_FORWARD, _GUIDE_BACKWARD)
    record = HarmonicProbeRecord('w', unit='m')
    for frequency in _PROBE_FREQUENCIES[::-1]:   # recorded from the top: the result sorts them
        record.record(frequency, complex(_two_wave(frequency, _PROBE_PERIOD, _GUIDE_FORWARD, _GUIDE_BACKWARD)))
    results = {'p.barrier': _xy(_BARRIER_Y, a=barrier),
               'p.guide': _xy(_GUIDE_Y, a_re=guide.real, a_im=guide.imag, b_re=guide.real),
               'p.probe': harmonic_probe_result(record),
               'p.step': _xy(_STEP_SIZES, v=2.0 + 3.0 * _STEP_SIZES ** 2),
               'p.wiggle': _xy(_STEP_SIZES, v=np.array([1.0, 3.0, 2.0]))}

    def derived(source, expression, operation, **options):
        return result_value(results[source], DerivedValueSpec('v', expression, operation=operation, source=source,
                                                              **options), {})

    window = [_BARRIER_MARGIN, _BARRIER_LENGTH - _BARRIER_MARGIN]
    add('two_exp_kappa', derived('p.barrier', 'a', 'two_exp_fit', fit='kappa', window=window), kappa, _TWO_TERM_RTOL)
    add('two_exp_decay_length', derived('p.barrier', 'a', 'two_exp_fit', fit='decay_length', window=window),
        _BARRIER_DECAY, _TWO_TERM_RTOL)
    add('two_exp_amplitude_start', derived('p.barrier', 'a', 'two_exp_fit', fit='amplitude_start', window=window),
        _BARRIER_A * math.exp(-kappa * _BARRIER_MARGIN), _TWO_TERM_RTOL)
    add('two_exp_amplitude_end', derived('p.barrier', 'a', 'two_exp_fit', fit='amplitude_end', window=window),
        _BARRIER_B * math.exp(-kappa * _BARRIER_MARGIN), _TWO_TERM_RTOL)
    add('two_exp_r_squared', derived('p.barrier', 'a', 'two_exp_fit', fit='r_squared', window=window), 1.0, 1e-9)
    add('two_wave_beta', derived('p.guide', 'a_re', 'two_wave_fit', fit='beta'), 2.0 * math.pi / _GUIDE_WAVELENGTH,
        _TWO_TERM_RTOL)
    add('two_wave_forward_abs', derived('p.guide', 'a_re', 'two_wave_fit', fit='forward_abs'), abs(_GUIDE_FORWARD),
        _TWO_TERM_RTOL)
    add('two_wave_forward_phase', derived('p.guide', 'a_re', 'two_wave_fit', fit='forward_phase'),
        float(np.angle(_GUIDE_FORWARD)), _TWO_TERM_RTOL)
    add('two_wave_backward_phase', derived('p.guide', 'a_re', 'two_wave_fit', fit='backward_phase'),
        float(np.angle(_GUIDE_BACKWARD)), _TWO_TERM_RTOL)
    add('two_wave_reflection_abs', derived('p.guide', 'a_re', 'two_wave_fit', fit='reflection_abs'),
        abs(_GUIDE_BACKWARD) / abs(_GUIDE_FORWARD), _TWO_TERM_RTOL)
    add('two_wave_r_squared', derived('p.guide', 'a_re', 'two_wave_fit', fit='r_squared'), 1.0, 1e-9)
    add('two_wave_harmonic_probe_beta', derived('p.probe', 'w_re', 'two_wave_fit', fit='beta'),
        2.0 * math.pi / _PROBE_PERIOD, _TWO_TERM_RTOL)
    add('two_wave_harmonic_probe_backward_abs', derived('p.probe', 'w_re', 'two_wave_fit', fit='backward_abs'),
        abs(_GUIDE_BACKWARD), _TWO_TERM_RTOL)
    add_raises('two_wave_needs_re_name', lambda: derived('p.guide', 'a_re * 2', 'two_wave_fit', fit='beta'))
    add_raises('two_wave_needs_im_sibling', lambda: derived('p.guide', 'b_re', 'two_wave_fit', fit='beta'))
    add('richardson_step_extrapolated', derived('p.step', 'v', 'richardson', fit='extrapolated'), 2.0,
        _RICHARDSON_RTOL)
    add('richardson_step_order', derived('p.step', 'v', 'richardson', fit='order'), 2.0, _RICHARDSON_RTOL)
    add('richardson_step_coefficient', derived('p.step', 'v', 'richardson', fit='coefficient'), 3.0, 1e-7)
    add('richardson_step_error_estimate', derived('p.step', 'v', 'richardson', fit='error_estimate'),
        3.0 * 0.1 ** 2, 1e-6)
    add_raises('richardson_alternating_raises', lambda: derived('p.wiggle', 'v', 'richardson', fit='extrapolated'))
    counts = np.asarray(_CELL_COUNTS)
    derived_by_name = {'v': list(5.0 - 4.0 * counts ** -1.5), 'other': [None, 1.0, 'nan', 2.0]}
    sweep_record = sweep_richardson('n_cells', _CELL_COUNTS, derived_by_name, 'v')
    add('sweep_richardson_extrapolated', sweep_record['extrapolated'], 5.0, _RICHARDSON_RTOL)
    add('sweep_richardson_order', sweep_record['order'], -1.5, _RICHARDSON_RTOL)
    add('sweep_richardson_coefficient', sweep_record['coefficient'], -4.0, 1e-7)
    add('sweep_richardson_error_estimate', sweep_record['error_estimate'], 4.0 * 80.0 ** -1.5, 1e-6)
    sweep_xy = sweep_derived_xy('n_cells', _CELL_COUNTS, derived_by_name)
    add('sweep_derived_xy_sorted', float(np.sum(np.abs(sweep_xy['x'] - np.sort(counts)))), 0.0, 0.0)
    add('sweep_derived_xy_nan', float(np.isnan(sweep_xy['series']['other']).sum()), 2.0, 0.0)
    return checks.result()


def _check_multi_peak_fits(results_by_name):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    from .analytic import fit_problem, fit_quantities, result_value
    from .peak_search import PeakSearch

    checks = SubChecks()
    add, add_raises = checks.add_relative, checks.add_raises

    peaks = _PEAKS_OFFSET + sum(amplitude / (1.0 + (2.0 * (_PEAKS_X - center) / fwhm) ** 2)
                                for center, fwhm, amplitude in zip(_PEAK_CENTERS, _PEAK_FWHMS, _PEAK_AMPLITUDES))
    line = _LINE_OFFSET + 1.0 / (1.0 + (2.0 * (_LINE_X - _LINE_CENTER) / _LINE_FWHM) ** 2)
    poles = [center * (1.0 + 0.5j / q) for center, q in zip(_POLE_CENTERS, _POLE_QS)]
    response = (0.3 - 0.2j + (0.05 + 0.02j) * (_POLE_FREQUENCIES - 1.0e6) / 1.0e4
                + sum(residue / (_POLE_FREQUENCIES - pole) for residue, pole in zip(_POLE_RESIDUES, poles)))
    # the poles listed from the top: the record pairs w_re / w_im on the sorted abscissa
    results = {'p.peaks': _xy(_PEAKS_X, T=peaks), 'p.line': _xy(_LINE_X, T=line),
               'p.poles': _xy(_POLE_FREQUENCIES[::-1], w_re=response.real[::-1], w_im=response.imag[::-1])}

    def derived(source, expression, operation, **options):
        return result_value(results[source], DerivedValueSpec('v', expression, operation=operation, source=source,
                                                              **options), {})

    for k, center in enumerate(_PEAK_CENTERS, start=1):
        add(f'multi_lorentz_center_{k}', derived('p.peaks', 'T', 'multi_lorentz_fit', fit=f'center_{k}', degree=3),
            center, _CENTER_RTOL)
    add('multi_lorentz_fwhm_2', derived('p.peaks', 'T', 'multi_lorentz_fit', fit='fwhm_2', degree=3),
        _PEAK_FWHMS[1], _CENTER_RTOL)
    add('multi_lorentz_amplitude_3', derived('p.peaks', 'T', 'multi_lorentz_fit', fit='amplitude_3', degree=3),
        _PEAK_AMPLITUDES[2], _CENTER_RTOL)
    add('multi_lorentz_q_1', derived('p.peaks', 'T', 'multi_lorentz_fit', fit='q_1', degree=3),
        _PEAK_CENTERS[0] / _PEAK_FWHMS[0], _CENTER_RTOL)
    add('multi_lorentz_offset', derived('p.peaks', 'T', 'multi_lorentz_fit', fit='offset', degree=3), _PEAKS_OFFSET,
        _CENTER_RTOL)
    add('multi_lorentz_spacing', derived('p.peaks', 'T', 'multi_lorentz_fit', fit='spacing', degree=3),
        0.5 * (_PEAK_CENTERS[2] - _PEAK_CENTERS[0]), _CENTER_RTOL)   # least-squares slope of three points
    add('multi_lorentz_r_squared', derived('p.peaks', 'T', 'multi_lorentz_fit', fit='r_squared', degree=3), 1.0,
        1e-9)
    add('multi_lorentz_single_line', derived('p.line', 'T', 'multi_lorentz_fit', fit='center_1', degree=1),
        _LINE_CENTER, _CENTER_RTOL)
    for k, (center, q) in enumerate(zip(_POLE_CENTERS, _POLE_QS), start=1):
        add(f'pole_frequency_{k}', derived('p.poles', 'w_re', 'pole_fit', fit=f'frequency_{k}', degree=2), center,
            _CENTER_RTOL)
        add(f'pole_q_{k}', derived('p.poles', 'w_re', 'pole_fit', fit=f'q_{k}', degree=2), q, _POLE_Q_RTOL)
    add('pole_fwhm_2', derived('p.poles', 'w_re', 'pole_fit', fit='fwhm_2', degree=2),
        _POLE_CENTERS[1] / _POLE_QS[1], _POLE_Q_RTOL)
    add('pole_residue_abs_1', derived('p.poles', 'w_re', 'pole_fit', fit='residue_abs_1', degree=2),
        abs(_POLE_RESIDUES[0]), _POLE_Q_RTOL)
    add('pole_spacing', derived('p.poles', 'w_re', 'pole_fit', fit='spacing', degree=2),
        _POLE_CENTERS[1] - _POLE_CENTERS[0], 1e-4)
    add('pole_r_squared', derived('p.poles', 'w_re', 'pole_fit', fit='r_squared', degree=2), 1.0, 1e-9)
    expected_names = ('frequency_1', 'q_1', 'fwhm_1', 'residue_abs_1', 'frequency_2', 'q_2', 'fwhm_2',
                      'residue_abs_2', 'spacing', 'r_squared')
    checks['fit_quantities_pole_fit'] = {'passed': fit_quantities('pole_fit', 2) == expected_names,
                                         'value': list(fit_quantities('pole_fit', 2))}
    checks['fit_quantities_one_line_no_spacing'] = {
        'passed': 'spacing' not in fit_quantities('multi_lorentz_fit', 1),
        'value': list(fit_quantities('multi_lorentz_fit', 1))}
    checks['fit_problem_degree_0_refused'] = {'passed': fit_problem('multi_lorentz_fit', 'center_1', 0) is not None,
                                              'value': fit_problem('multi_lorentz_fit', 'center_1', 0)}
    add_raises('multi_lorentz_line_beyond_degree',
               lambda: derived('p.peaks', 'T', 'multi_lorentz_fit', fit='center_4', degree=3))
    add_raises('multi_lorentz_too_few_peaks',
               lambda: derived('p.peaks', 'T', 'multi_lorentz_fit', fit='center_1', degree=4))
    # a Fano line (q 2) on a sloping background, by its samples and by a search
    center, fwhm = 1.5503e-6, 2.0e-9

    def fano(x):
        offset = 2.0 * (x - center) / fwhm
        return 0.3 + 1.0e5 * (x - center) + 0.1 * (2.0 + offset) ** 2 / (1.0 + offset ** 2)

    def searched(function, start, kind='max'):
        search = PeakSearch(list(start), kind, 'line', 0.01, 20)
        while (x := search.ask()) is not None:
            search.tell(x, function(x))
        return search.record()

    x = np.linspace(1.545e-6, 1.556e-6, 201)
    results['p.fano'] = _xy(x, T=fano(x))
    add('fano_fit_center', derived('p.fano', 'T', 'fano_fit', fit='center'), center, _CENTER_RTOL)
    add('fano_fit_fwhm', derived('p.fano', 'T', 'fano_fit', fit='fwhm'), fwhm, _CENTER_RTOL)
    found, fine = searched(fano, np.linspace(1.545e-6, 1.556e-6, 6)), np.linspace(center - fwhm, center + fwhm, 200001)
    add('peak_search_fano_fwhm', found['fwhm'], fwhm, 0.02)
    checks['peak_search_fano_position'] = {
        'passed': abs(found['position'] - fine[np.argmax(fano(fine))]) <= 0.02 * fwhm and found['runs'] <= 16,
        'value': found}
    add_raises('peak_search_edge', lambda: searched(lambda x: 1.0 / (1.0 + x * x), np.linspace(0.5, 3.0, 6)))
    add_raises('peak_search_two_lines', lambda: searched(
        lambda x: 1.0 / (1.0 + (x - 0.75) ** 2) + 1.0 / (1.0 + (x + 0.75) ** 2), np.linspace(-4.0, 4.0, 9)))
    add_raises('pole_fit_needs_re_name', lambda: derived('p.poles', 'w_re * 2', 'pole_fit', fit='q_1', degree=2))
    return checks.result()


def _check_harmonic_probe_record(results_by_name):
    """core.harmonic_probe record / replace / series round trip (the check lives in core, which imports no model)."""
    from ..core.selftests_harmonic_probe import check_harmonic_probe_record
    checks = SubChecks()
    check_harmonic_probe_record(checks.add)
    return checks.result()


def _check_probe_rows_parking(results_by_name):
    """core.monitors ProbeRows host parking bookkeeping (the check lives in core, which imports no model)."""
    from ..core.selftests_monitors import check_probe_rows_parking
    checks = SubChecks()
    check_probe_rows_parking(checks.add)
    return checks.result()


def _quantum_check(name):
    """Case check running quantum.selftests.<name> (the checks live in quantum, which imports no model)."""
    def check(results_by_name):
        from ..quantum import selftests
        checks = SubChecks()
        getattr(selftests, name)(checks.add)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


def _check_quantum_transducer(results_by_name):
    """quantum.selftests_transducer (its own module; quantum imports no model)."""
    from ..quantum.selftests_transducer import check_quantum_transducer
    checks = SubChecks()
    check_quantum_transducer(checks.add)
    return checks.result()


def _check_quantum_counter_propagating(results_by_name):
    """quantum.selftests_counter_propagating (its own module; quantum imports no model)."""
    from ..quantum.selftests_counter_propagating import check_quantum_counter_propagating
    checks = SubChecks()
    check_quantum_counter_propagating(checks.add)
    return checks.result()


def _check_quantum_photothermal(results_by_name):
    """quantum.selftests_photothermal (its own module; quantum imports no model)."""
    from ..quantum.selftests_photothermal import check_quantum_photothermal
    checks = SubChecks()
    check_quantum_photothermal(checks.add)
    return checks.result()


def _check_soft_limits(results_by_name):
    """Param soft range (validation text, builder range check at both levels), the runner's long steps and hand-off."""
    from ..core.model_check import ERROR, WARNING, ModelCheck
    from ..core.solver_base import ONE_LONG_STEP, SUB_STEPS
    from ..coupling.runner import MultiphysicsRunner
    from .builder import _check_range
    from .schema import Param, check_value, soft_range_problem

    checks = SubChecks()
    param = Param('eps', 'float', 2.0, min=0.0, soft_min=1.0, soft_max=10.0, soft_consequence='it runs')
    plain = Param('eps', 'float', 2.0, min=0.0)
    problems = [soft_range_problem(param, raw, {'p': 0.5}) for raw in (1.0, 10.0, 'x', 'p', 11.0)]
    checks.add('soft_problem', problems[:3] == [None] * 3 and all(problems[3:]), value=problems)
    checks.add('soft_value_is_valid', check_value(param, 0.5, {}) is None and check_value(param, -1.0, {}) is not None
               and soft_range_problem(plain, 0.5, {}) is None)
    checks.add_raises('soft_outside_hard', lambda: Param('eps', 'float', 2.0, min=0.0, soft_min=-1.0,
                                                         soft_consequence='it runs'))
    checks.add_raises('needs_consequence', lambda: Param('eps', 'float', 2.0, soft_min=1.0))
    reports = []
    override, strict = ModelCheck(WARNING, reports.append), ModelCheck(ERROR, reports.append)
    checks.add_raises('refused', lambda: _check_range('x', param, 0.5, 2.0, model_check=strict))
    checks.add_raises('hard_limit_stays', lambda: _check_range('x', param, -1.0, 2.0, model_check=override))
    for lowest in (0.5, 0.4, 1.0):
        _check_range('x', param, lowest, 2.0, model_check=override)
    checks.add('overridden_reports_once', len(reports) == 1 and reports[0].endswith('it runs'), value=list(reports))

    class Solver:
        def __init__(self, limit, long_step=None):
            self.limit, self.long_step = limit, long_step

        def dt_limit(self):
            return self.limit

    def prepared(long_step, every):
        runner = MultiphysicsRunner()
        runner.add('fast', Solver(1.0))
        runner.add('slow', Solver(2.0, long_step), every=every)
        return runner.prepare()
    checks.add_raises('explicit_long_step', lambda: prepared(None, 3))
    checks.add('implicit_long_step', [len(prepared(step, every)) for step, every in (
        (ONE_LONG_STEP, 3), (ONE_LONG_STEP, 2), (SUB_STEPS, 3), (None, 2))] == [1, 0, 0, 0])

    class Stepped(Solver):   # a feature may link two of these, so they alternate beside a solver that takes chunks
        def step(self, t, dt):
            calls.append((self.name, t))

    class Chunked(Solver):
        def advance_ticks(self, n_ticks, t, dt, stop_time):
            calls.append((self.name, n_ticks))
            return n_ticks, t + n_ticks * dt

    calls, runner = [], MultiphysicsRunner()
    for name, solver in (('fluid', Stepped(1.0)), ('wave', Chunked(1.0)), ('solid', Stepped(1.0))):
        runner.add(name, solver)
    runner.advance(2)
    checks.add('hand_off_order', (runner.tick, runner.t) == (2, 2.0) and calls == [
        ('fluid', 0.0), ('solid', 0.0), ('fluid', 1.0), ('solid', 1.0), ('wave', 2)], value=calls)
    return checks.result()


def _thin_film_check(name):
    """Case check running thin_film.selftests.<name> (the checks live in thin_film, which imports no model)."""
    def check(results_by_name):
        from ..thin_film import selftests
        checks = SubChecks()
        with warnings.catch_warnings():   # the closed forms are those of lossless media
            warnings.filterwarnings('ignore', message='.*absorption (given|was measured)')
            getattr(selftests, name)(checks.add)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


def _materials_check(name):
    """Case check running materials.selftests.<name> (the checks live in materials, which imports no model)."""
    def check(results_by_name):
        from ..materials import selftests
        checks = SubChecks()
        getattr(selftests, name)(checks.add)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


def _quantum_well_check(name):
    """Case check running quantum_well.selftests.<name> (the checks live in quantum_well, which imports no model)."""
    def check(results_by_name):
        from ..quantum_well import selftests
        checks = SubChecks()
        getattr(selftests, name)(checks.add)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


def _laser_check(name):
    """Case check running laser.selftests.<name> on a SubChecks (the checks live in laser, which imports no model)."""
    def check(results_by_name):
        from ..laser import selftests
        checks = SubChecks()
        getattr(selftests, name)(checks)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


def _photonic_link_check(name, module='selftests'):
    """Case check running photonic_link.<module>.<name> on a SubChecks (the checks live in photonic_link, which
    imports no model)."""
    def check(results_by_name):
        import importlib
        checks = SubChecks()
        getattr(importlib.import_module(f'..photonic_link.{module}', __package__), name)(checks)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


# photonic_link_line_from_fields: copper coax (core, bore, outside of the shield [m]) in a lossy dielectric; the
# skin depth, 1.5 and 0.5 um, is at least two elements
_COAX_RADII, _COAX_BOX, _COAX_ELEMENT = (2e-6, 4.6e-6, 6e-6), 13e-6, 0.25e-6
_COAX_COPPER, _COAX_FILLING = 5.8e7, (4.0, 0.08)     # S/m; eps_dc, eps_dc_loss
_COAX_FREQUENCIES = [2e9, 2e10]                      # Hz


def _coaxial_section_spec():
    """The coax as magnetic_fields_ac with impedance_matrix 'Z' and electric_currents_ac with admittance_matrix 'Y' on
    one mesh of P2 triangles, swept over f."""
    core, bore, back = _COAX_RADII

    def circle(name, radius):
        return GeometrySpec(name, 'circle', {'cx': 0.5 * _COAX_BOX, 'cy': 0.5 * _COAX_BOX, 'r': radius})
    conductors = ('core', 'shield')
    settings = {'discretization': 'quadratic', 'frequency': 'f'}
    return ModelSpec(
        title='Self-test: line parameters of a coaxial cross-section',
        parameters=[ParameterSpec('f', _COAX_FREQUENCIES[0], 'frequency [Hz]')],
        domain=DomainSpec(size_x=_COAX_BOX, size_y=_COAX_BOX),
        geometry=[circle('can', back), circle('bore', bore), circle('core', core),
                  GeometrySpec('shield', 'difference', {'base': 'can', 'subtract': ['bore']})],
        materials=[MaterialSpec('dielectric', properties=dict(zip(('eps_dc', 'eps_dc_loss'), _COAX_FILLING)),
                                selection=['all']),
                   MaterialSpec('copper', properties={'sigma_dc': _COAX_COPPER}, selection=list(conductors))],
        physics=[
            PhysicsSpec('magnetic', 'magnetic_fields_ac', settings=dict(settings), features=[
                *(FeatureSpec(name, 'coil', [name], {'conductor': 'solid', 'drive': 'current', 'current': 1.0})
                  for name in conductors), FeatureSpec('Z', 'impedance_matrix', [], {})]),
            PhysicsSpec('currents', 'electric_currents_ac', settings={**settings, 'thickness': 2.0}, features=[
                *(FeatureSpec(name, 'terminal', [name], {'drive': 'voltage', 'voltage': float(name == 'core')})
                  for name in conductors), FeatureSpec('Y', 'admittance_matrix', [], {})])],
        meshes=[MeshSpec(name='triangles', kind='triangles', mode='uniform', dx=_COAX_ELEMENT)],
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY, sweep=SweepSpec('f', list(_COAX_FREQUENCIES))))


def _check_line_from_fields(results_by_name):
    from ..photonic_link.selftests_travelling_wave import check_link_coaxial_section
    results, checks = results_by_name['run'], SubChecks()
    check_link_coaxial_section(checks, results.sweep_result('magnetic', 'Z'), results.sweep_result('currents', 'Y'),
                               *_COAX_RADII, _COAX_COPPER, *_COAX_FILLING)
    return checks.result()


def _web_check(name):
    """Case check running web.selftests.<name> on a SubChecks."""
    def check(results_by_name):
        import importlib
        checks = SubChecks()
        getattr(importlib.import_module('..web.selftests', __package__), name)(checks)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


def _photonic_circuit_check(name, module='selftests'):
    """Case check running photonic_circuit.<module>.<name> on a SubChecks."""
    def check(results_by_name):
        import importlib
        checks = SubChecks()
        getattr(importlib.import_module(f'..photonic_circuit.{module}', __package__), name)(checks)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


def _circuit_check(name, module='selftests'):
    """Case check running circuit.<module>.<name> (the checks live in circuit, which imports no model outside its
    selftests modules)."""
    def check(results_by_name):
        import importlib
        checks = SubChecks()
        getattr(importlib.import_module(f'..circuit.{module}', __package__), name)(checks.add)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


def _check_superconducting_film(results_by_name):
    from ..core.selftests_superconducting_film import check_superconducting_film
    checks = SubChecks()
    check_superconducting_film(checks.add)
    return checks.result()


def _check_spectral_gap(results_by_name):
    """core.spectral_gap, the matrix model of a band gap (the check lives in core, which imports no model)."""
    from ..core.selftests_spectral_gap import check_spectral_gap
    checks = SubChecks()
    check_spectral_gap(checks.add)
    return checks.result()


def _core_circuit_check(name):
    """Case check running core.selftests_circuit.<name> (the electrical circuit engine; core imports no model)."""
    def check(results_by_name):
        from ..core import selftests_circuit
        checks = SubChecks()
        getattr(selftests_circuit, name)(checks.add)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


def _circuit_lle_check(name):
    """Case check running circuit.selftests_lle.<name> (the Lugiato-Lefever comb checks)."""
    def check(results_by_name):
        from ..circuit import selftests_lle
        checks = SubChecks()
        getattr(selftests_lle, name)(checks.add)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


def _switched_slab(waveform):
    """Two-electrode electric_currents_transient slab whose terminal follows `waveform`, swept over t_on."""
    return ModelSpec(
        title='Self-test: a waveform with parameters',
        parameters=[ParameterSpec('t_on', 1e-3), ParameterSpec('V0', 2.0)],
        domain=DomainSpec(size_x=1e-3, size_y=1e-3),
        materials=[MaterialSpec('film', properties={'sigma_dc': 1e-3, 'eps_dc': 4.0}, selection=['all'])],
        physics=[PhysicsSpec('currents', 'electric_currents_transient', settings={'time_step': 1e-4}, features=[
            FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'voltage', 'voltage': 'V0', 'waveform': waveform}),
            FeatureSpec('ground', 'ground', ['x_hi'], {})])],
        meshes=[MeshSpec('triangles', kind='triangles', mode='uniform', dx=5e-4)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(settings={'duration': 5e-3}, sweep=SweepSpec('t_on', [1e-3, 3e-3])))


def _check_text_parameters(results_by_name):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    from ..core.circuit_netlist import parse_netlist
    from ..core.circuit_sources import parse_source
    from .braced_text import with_numbers
    from .schema import get_registry
    from .validate import validate

    checks, registry = SubChecks(), get_registry()

    def source(text, t_on):
        return parse_source(with_numbers(text, 'braces', {'t_on': t_on}).split(), 'text')

    for t_on in (0.25, 0.5):
        times, levels = source('PWL(0 0 {t_on} 1 {t_on + 2*ms} -1)', t_on).pwl
        checks.add(f'pwl at {t_on}', np.array_equal(times, [0.0, t_on, t_on + 2e-3])
                   and np.array_equal(levels, [0.0, 1.0, -1.0]), [times, levels])
        pulse = source('PULSE(0,{2*t_on},1m,0,0,{t_on},1)', t_on).pulse
        checks.add(f'pulse at {t_on}', tuple(pulse[:7]) == (0.0, 2.0 * t_on, 1e-3, 0.0, 0.0, t_on, 1.0), pulse)
    plain = 'PULSE(0 1 1m 0 0 2u 1meg)'
    checks.add('text without braces unchanged', with_numbers(plain, 'braces', {}) is plain)
    netlist = ('.param VH=3 ; of the netlist, not the model {x\n* {y}\n.subckt load p PARAMS: R={R_load}\n'
               'R1 p 0 {R}\n.ends\nV1 a 0 PULSE(0 {VH} {t_on} 0 0 1 2)\nX1 a load\nX2 a load R={2*R_load}\n')
    elements = {element.name: element for element in parse_netlist(with_numbers(
        netlist, 'netlist', {'R_load': 50.0, 't_on': 0.5, 'VH': 9.0}), 'text').elements}
    checks.add('netlist', elements['X1.R1'].value == 50.0 and elements['X2.R1'].value == 100.0
               and elements['V1'].source.pulse[1:3] == (3.0, 0.5), str(elements))
    for label, text, form in (('time', 'PWL(0 0 {t} 1)', 'braces'), ('suffix', 'PWL(0 0 {t_on}m 1)', 'braces'),
                              ('open brace', 'PWL(0 0 {t_on 1)', 'braces'),
                              ('netlist parameter', '.param q=2\nR1 a 0 {q*t_on}\n', 'netlist')):
        checks.add_raises(f'refuses {label}', lambda text=text, form=form: with_numbers(text, form, {'t_on': 0.5}))

    def errors(waveform, reuse_build=False):
        spec = _switched_slab(waveform)
        spec.study.sweep.reuse_build = reuse_build
        return [issue.message for issue in validate(spec, registry) if issue.level == 'error']

    sound = errors('PWL(0 0 {t_on} 0 4m 1)')
    checks.add('sweep of a switching time', not sound, sound)
    late = errors('PWL(0 0 {t_on} 0 2m 1)')
    checks.add('times out of order at one sweep value', len(late) == 1 and 'sweep value 2' in late[0]
               and 'PWL times must increase' in late[0], late)
    unknown = errors('PWL(0 0 {t_of} 0 4m 1)')
    checks.add('unknown name', len(unknown) == 1 and "'t_of'" in unknown[0] and "'t_on'" in unknown[0], unknown)
    reused = errors('PWL(0 0 {t_on} 0 4m 1)', reuse_build=True)
    checks.add('no reused build', any("waveform uses 't_on'" in message for message in reused), reused)
    renamed = _switched_slab('PWL(0 0 {t_on} 0 {2*hour} 1)')
    renamed.parameters += [ParameterSpec('hour', 1.0), ParameterSpec('later', 'hour + t_on')]   # of an older file
    renamed.rename_parameter('t_on', 't_switch', registry)
    renamed.rename_parameter('hour', 'n_hours', registry)
    checks.add('rename', renamed.physics[0].features[0].params['waveform'] == 'PWL(0 0 {t_switch} 0 {2*n_hours} 1)'
               and renamed.parameter('later').expression == 'n_hours + t_switch',
               renamed.physics[0].features[0].params['waveform'])
    return checks.result()


_COMPLEX_RTOL = 1e-12   # complex intermediates against Python / scipy on the same numbers: round-off only
# a viscoelastic sphere drag reference (complex shear modulus G, complex wave number lam; SI values of order one)
_VISCO_PARAMETERS = {'a': 0.7, 'G0': 2.0, 'eta': 0.3, 'w': 1.5, 'mu': 0.4, 'rho': 1.2, 'X': 0.9}
_VISCO_SHEAR = '(G0*(1 + 1j*eta) + 1j*w*mu)'
_VISCO_LAM = f'(1j*w*sqrt(rho/{_VISCO_SHEAR}))'   # principal root
_VISCO_DRAG = f're(-6*pi*a*{_VISCO_SHEAR}*X*(1 + {_VISCO_LAM}*a + {_VISCO_LAM}**2*a**2/9))'


def _check_expressions_complex(results_by_name):
    """Every sub-check pass / fail; error = number of failed sub-checks, tolerance 0."""
    import cmath

    from scipy import special

    from .expressions import compile_expression, evaluate_parameters, evaluate_scalar

    checks = SubChecks()
    add, add_raises = checks.add_relative, checks.add_raises

    def value(text, namespace=None):
        return compile_expression(text).evaluate(dict(namespace or {}))

    add('literal_product_re', value('re(2.5j * 2j)'), -5.0, 0.0)
    add('product_re', value('re((1 + 2j)*(3 - 1j))'), 5.0, _COMPLEX_RTOL)
    add('product_im', value('im((1 + 2j)*(3 - 1j))'), 5.0, _COMPLEX_RTOL)
    add('conj_im', value('im(conj(1 + 2j))'), -2.0, 0.0)
    add('arg_negative_real', value('arg(-1 + 0j)'), math.pi, _COMPLEX_RTOL)
    add('principal_sqrt_negative_axis', value('im(sqrt(-4 + 0j))'), 2.0, _COMPLEX_RTOL)
    add('principal_sqrt_re', value('re(sqrt(-3 - 4j))'), 1.0, _COMPLEX_RTOL)
    add('principal_sqrt_im', value('im(sqrt(-3 - 4j))'), -2.0, _COMPLEX_RTOL)
    add('abs_modulus', value('abs(3 + 4j)'), 5.0, _COMPLEX_RTOL)
    add('exp_euler', value('re(exp(1j*pi/3))'), 0.5, _COMPLEX_RTOL)
    checks.add('sqrt_negative_real_nan', math.isnan(value('sqrt(a)', {'a': -4.0})), value('sqrt(a)', {'a': -4.0}))
    checks.add('log_negative_real_nan', math.isnan(value('log(-1)')))
    checks.add('real_expression_real_table', not compile_expression('sqrt(x) + j0(x) * (x > 0)').complex_values)
    checks.add('literal_complex_table', compile_expression('re(1j * x)').complex_values)
    # ** = pow, numpy power semantics for real operands of any scalar type; the principal power needs a complex one
    checks.add('power_real_table', not compile_expression('x**(1/3) > 0').complex_values)
    for label, base in (('python_float', -8.0), ('numpy_scalar', np.float64(-8.0))):
        for spelling, text in (('operator', 'a**(1/3)'), ('pow', 'pow(a, 1/3)')):
            result = value(text, {'a': base})
            checks.add(f'fractional_power_negative_nan_{label}_{spelling}', math.isnan(result), repr(result))
    checks.add('fractional_power_negative_literal_nan', math.isnan(value('(-8)**(1/3)')))
    principal = cmath.exp(cmath.log(-8.0) / 3.0)
    add('principal_power_re', value('re((-8 + 0j)**(1/3))'), principal.real, _COMPLEX_RTOL)
    add('principal_power_im', value('im((-8 + 0j)**(1/3))'), principal.imag, _COMPLEX_RTOL)
    checks.add('pow_equals_operator_complex', value('re(pow(-8 + 0j, 1/3)) - re((-8 + 0j)**(1/3))') == 0.0
               and value('im(pow(-8 + 0j, 1/3)) - im((-8 + 0j)**(1/3))') == 0.0)
    add('integer_power_negative_square', value('(-2)**2'), 4.0, 0.0)
    add('integer_power_negative_cube', value('a**3', {'a': -2.0}), -8.0, 0.0)
    add('pow_equals_operator_real', value('pow(a, 2.5)', {'a': 3.0}), value('a**2.5', {'a': 3.0}), 0.0)

    # the viscoelastic reference, G and lam inlined (lam also as a parameter), against cmath
    visco = _VISCO_PARAMETERS
    shear = visco['G0'] * (1.0 + 1j * visco['eta']) + 1j * visco['w'] * visco['mu']
    lam = 1j * visco['w'] * cmath.sqrt(visco['rho'] / shear)
    expected = (-6.0 * math.pi * visco['a'] * shear * visco['X']
                * (1.0 + lam * visco['a'] + lam ** 2 * visco['a'] ** 2 / 9.0)).real
    add('visco_reference_inlined', value(_VISCO_DRAG, visco), expected, _COMPLEX_RTOL)
    add('visco_lam_im', value(f'im{_VISCO_LAM}', visco), lam.imag, _COMPLEX_RTOL)
    for text, expected in (('3*kV/mm', 3e6), ('2*MV', 2e6), ('5*mV', 5e-3), ('1.5*kA', 1500.0), ('2*kW', 2000.0),
                           ('200*GPa', 2e11), ('35*MPa', 3.5e7), ('90*minute/hour', 1.5), ('8*hour', 28800.0)):
        add(f'unit {text}', value(text), expected, _COMPLEX_RTOL)
    add_raises('parameter_named_as_a_unit_refused', lambda: evaluate_parameters([('hour', 2.0), ('b', '3*hour')]))
    add_raises('complex_parameter_refused', lambda: evaluate_parameters([('w', '2'), ('lam', '1j*w')]))
    add_raises('complex_scalar_refused', lambda: evaluate_scalar('sqrt(-4 + 0j)', {}))
    try:
        value('1j * w', visco)
        checks.add('complex_result_message', False, 'nothing raised')
    except ValueError as exc:
        checks.add('complex_result_message', 're(...)' in str(exc) and 'gives complex values' in str(exc), str(exc))

    # complex Bessel functions against scipy.special on the same complex numbers
    z = 1.3 + 0.8j
    add('besselj_re', value('re(besselj(0, z0))', {'z0': z}), special.jv(0, z).real, _COMPLEX_RTOL)
    add('bessely_im', value('im(bessely(1, z0))', {'z0': z}), special.yv(1, z).imag, _COMPLEX_RTOL)
    add('besseli_re', value('re(besseli(2, 1.3 + 0.8j))'), special.iv(2, z).real, _COMPLEX_RTOL)
    add('besselk_im', value('im(besselk(1, 1.3 + 0.8j))'), special.kv(1, z).imag, _COMPLEX_RTOL)
    add('spherical_jn_re', value('re(spherical_jn(1, 1.3 + 0.8j))'), special.spherical_jn(1, z).real,
        _COMPLEX_RTOL)
    add('spherical_yn_derivative_im', value('im(spherical_yn(2, 1.3 + 0.8j, 1))'),
        special.spherical_yn(2, z, derivative=True).imag, _COMPLEX_RTOL)
    add('besselj_real_argument', value('besselj(1, 2.5)'), special.j1(2.5), _COMPLEX_RTOL)
    add_raises('spherical_fractional_order_refused', lambda: value('re(spherical_jn(1.5, 1j))'))
    add_raises('real_bessel_complex_refused', lambda: value('re(j0(1j))'))
    add_raises('floor_complex_refused', lambda: value('floor(re(1j) + 2j)'))
    add_raises('max_complex_refused', lambda: value('re(max(1j, 2))'))
    add_raises('comparison_complex_refused', lambda: value('(1j*w > 0)', visco))
    add_raises('complex_power_comparison_refused', lambda: value('(a - 1 + 0j)**(1/3) > 0', {'a': 0.0}))

    # arrays (numpy): a Womersley-type profile with J0 of a complex argument, real results, real arrays stay real
    radius = np.linspace(0.0, 1.0, 11)
    profile = value('re(1 - besselj(0, alpha*1j**1.5*r) / besselj(0, alpha*1j**1.5))', {'alpha': 3.0, 'r': radius})
    womersley = (1.0 - special.jv(0, 3.0 * 1j ** 1.5 * radius) / special.jv(0, 3.0 * 1j ** 1.5)).real
    checks.add_error('womersley_profile', float(np.max(np.abs(profile - womersley))), 1e-12)
    checks.add('womersley_real_dtype', profile.dtype == np.float64, str(profile.dtype))
    euler = value('re(exp(1j*x)) - cos(x) + abs(exp(1j*x))', {'x': radius})
    checks.add_error('array_euler', float(np.max(np.abs(euler - 1.0))), 1e-14)
    field = np.linspace(-1.0, 1.0, 9, dtype=np.float32)
    real_field = value('sqrt(T) * 2 + T', {'T': field})
    checks.add('real_array_stays_float32', real_field.dtype == np.float32, str(real_field.dtype))
    checks.add('real_array_sqrt_negative_nan', bool(np.isnan(real_field[0]) and not np.isnan(real_field[-1])))
    power_field = value('T**0.5 + T**2', {'T': field})
    checks.add('real_array_power_float32', power_field.dtype == np.float32, str(power_field.dtype))
    checks.add('real_array_power_negative_nan', bool(np.isnan(power_field[0]) and not np.isnan(power_field[-1])))
    principal = value('im(sqrt(T + 0j))', {'T': field})
    checks.add_error('array_principal_sqrt', float(np.max(np.abs(principal - np.sqrt(np.maximum(-field, 0.0))))),
                     1e-6)
    add_raises('array_complex_result_refused', lambda: value('T * 1j', {'T': field}))
    return checks.result()


# operation 'expression': a 1D slab (100 cells) with a uniform heat source Q_in, swept; N_int / rho_int = Q_in exactly
_GLOBAL_RUN = 'global_expression'
_SLAB_LENGTH, _SLAB_CELL = 1e-3, 1e-5          # m
_SOURCE_DENSITIES = (1e8, 4e8)                 # W/m^3 (float32-exact): c_eff = sqrt(Q_in) = 1e4, 2e4
_GLOBAL_RTOL = 1e-5                            # float32 field values summed in the two integrals


def _global_derived_values():
    """Two field integrals, then two 'expression' values over them (and a parameter) in list order."""
    return [DerivedValueSpec('N_int', 'heat_Q_ext', operation='integral'),
            DerivedValueSpec('rho_int', '1', operation='integral'),
            DerivedValueSpec('c_eff', 'sqrt(N_int / rho_int)', operation='expression', reference='sqrt(Q_in)',
                             tolerance=_GLOBAL_RTOL),
            DerivedValueSpec('c_ratio', 'c_eff**2 / Q_in', operation='expression',   # missed but at the first value
                             reference=f'Q_in / {_SOURCE_DENSITIES[0]!r}', tolerance=0.1)]


def _global_expression_specs():
    """The heated 1D slab (x_hi held at 300 K), stationary on the CPU, Q_in swept over _SOURCE_DENSITIES."""
    spec = ModelSpec(
        title="Self-test: derived values of operation 'expression'",
        parameters=[ParameterSpec('Q_in', repr(_SOURCE_DENSITIES[0]))],
        domain=DomainSpec(size_x=_SLAB_LENGTH, size_y=None),
        materials=[MaterialSpec('slab', properties={'k': 1.0}, selection=['all'])],
        physics=[PhysicsSpec('heat', 'heat', settings={'geometry': 'planar', 'T0': 300.0}, features=[
            FeatureSpec('source', 'heat_source', ['all'], {'Q': 'Q_in'}),
            FeatureSpec('sink', 'temperature', ['x_hi'], {'temperature': 300.0})])],
        mesh=MeshSpec(mode='uniform', dx=_SLAB_CELL),
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY, sweep=SweepSpec('Q_in', list(_SOURCE_DENSITIES))),
        derived_values=_global_derived_values())
    return {_GLOBAL_RUN: spec}


def _check_global_expression(results_by_name):
    """Run values and sweep table of the 'expression' values, their parity-sector recompute, and validation of
    forward / self / unknown / field / coordinate names, a selection and a source."""
    from .schema import get_registry
    from .study_sectors import _recompute_value_expressions
    from .validate import validate

    checks = SubChecks()
    add = checks.add_relative

    summary = results_by_name[_GLOBAL_RUN].summary()
    derived = summary['derived']
    add('c_eff_final', derived['c_eff'], math.sqrt(_SOURCE_DENSITIES[-1]), _GLOBAL_RTOL)
    add('c_ratio_final', derived['c_ratio'], 1.0, 2.0 * _GLOBAL_RTOL)
    add('c_eff_derived_error', summary['derived_error']['c_eff'], 0.0, _GLOBAL_RTOL)
    sweep = summary.get('sweep') or {}
    swept = list((sweep.get('derived') or {}).get('c_eff') or [])
    if len(swept) != len(_SOURCE_DENSITIES):
        checks['sweep_table'] = {'passed': False, 'value': swept}
    for index, (value, density) in enumerate(zip(swept, _SOURCE_DENSITIES)):
        add(f'sweep_c_eff_{index}', float(value), math.sqrt(density), _GLOBAL_RTOL)

    told = [text for text in summary['warnings'] if 'toleranc' in text]
    checks.add('missed_tolerance_told', summary['status'] == 'completed' and len(told) == 1 and "'c_eff'" not in told[0]
               and "'c_ratio' is 1 at Q_in" in told[0] and f'{len(_SOURCE_DENSITIES) - 1} missed in '
               f"{len(_SOURCE_DENSITIES)} values of 'Q_in'" in told[0], told)

    spec = _global_expression_specs()[_GLOBAL_RUN]
    combined = {'N_int': 9.0, 'rho_int': 1.0, 'c_eff': math.nan, 'c_ratio': math.nan}
    recomputed = _recompute_value_expressions(spec, {'Q_in': 9.0}, combined)
    checks['sector_recompute'] = {'passed': recomputed == ['c_eff', 'c_ratio'] and combined['c_eff'] == 3.0
                                  and combined['c_ratio'] == 1.0, 'value': {'names': recomputed, **combined}}

    registry = get_registry()

    def errors_at(variant, name):
        return [issue.message for issue in validate(variant, registry)
                if issue.level == 'error' and tuple(issue.path) == ('derived', name)]

    good = {name: errors_at(spec, name) for name in ('c_eff', 'c_ratio')}
    checks['valid_spec'] = {'passed': not any(good.values()), 'value': good}
    refusals = {'forward_reference': ('c_eff', {'expression': 'sqrt(N_int / rho_int) + 0*c_ratio'}, 'listed after'),
                'self_reference': ('c_eff', {'expression': 'c_eff + 1'}, 'itself'),
                'unknown_name': ('c_eff', {'expression': 'sqrt(N_unknown)'}, 'N_unknown'),
                'field_name': ('c_eff', {'expression': 'sqrt(heat_T)'}, 'field or coordinate'),
                'coordinate': ('c_eff', {'expression': 'x * N_int'}, 'field or coordinate'),
                'selection': ('c_eff', {'selection': ['all']}, 'reads no fields'),
                'source': ('c_eff', {'source': 'heat.source'}, 'not a source')}
    for check_name, (name, changes, text) in refusals.items():
        variant = copy.deepcopy(spec)
        for attribute, value in changes.items():
            setattr(variant.derived_value(name), attribute, value)
        messages = errors_at(variant, name)
        checks[f'refuses_{check_name}'] = {'passed': any(text in message for message in messages),
                                           'value': messages}
    return checks.result(derived=derived)


ANALYTIC_SELFTEST_CASES = (
    SelfTestCase(
        name='analytic_calculus',
        label='Post-processing calculus: derived-curve gradient / cumtrapz, fits, far-field reductions',
        description='CPU checks of model.analytic on synthetic results (no model run): gradient(sin) vs cos and '
                    'cumtrapz(sin) vs 1 - cos as derived-curve references (curve_error <= 1e-4 at h = 5e-3), cumtrapz '
                    'of an input interpolated onto a longer abscissa integrating over the overlap only, windowed '
                    'integral (interpolated edges) and max, polyfit / exp_fit / lorentz_fit of exact model curves '
                    '(1e-6), fwhm and argmax of a Lorentzian line, and a Gaussian far-field beam centred on 0 rad: '
                    'argmax, fwhm (1 %), at a negative angle and a window across 0 (wrap-around); a table read in the '
                    'row where another column is largest or smallest; the bands of a sweep joined by number and their '
                    'complete gaps; the warning of a run that misses the tolerance of its references; level, slope '
                    'and their product across a sweep, also with a failed point. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_analytic_calculus,
        max_wall_time=10.0),
    SelfTestCase(
        name='analytic_two_term_fits',
        label='Post-processing fits: two-exponential, complex two-wave, Richardson extrapolation',
        description='CPU checks of model.analytic on synthetic results (no model run): two_exp_fit of A exp(-kappa y) '
                    '+ B exp(kappa (y - L)) inside 15 um margins of a 150 um barrier (kappa, decay length, end '
                    'amplitudes, 1e-6), two_wave_fit of A_f exp(-j beta y) + A_b exp(j beta y) pairing a_re with '
                    'a_im (beta, |A_f|, phases, |A_b / A_f|, 1e-6) and over a core.harmonic_probe result (w_re / '
                    'w_im vs frequency), its refusals (an expression other than one _re name, a missing _im '
                    'sibling), richardson of v = 2 + 3 h^2 on three step sizes and, through sweep_richardson, of v = '
                    '5 - 4 N^-1.5 on four cell counts swept out of order (extrapolated, order, coefficient, 1e-8 / '
                    '1e-7), alternating changes refused. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_two_term_fits,
        max_wall_time=10.0),
    SelfTestCase(
        name='analytic_multi_peak_fits',
        label='Post-processing fits: several Lorentzian peaks, complex resonance poles',
        description='CPU checks of model.analytic on synthetic results (no model run): multi_lorentz_fit of three '
                    'partly overlapping Lorentzian lines on an offset (centres, a width, an amplitude, q, offset, '
                    'spacing, 1e-6; R squared 1e-9) and of one line (degree 1), pole_fit of two complex poles at Q 2000 '
                    '/ 5000 with a linear complex background pairing w_re with w_im on a reversed abscissa '
                    '(frequencies 1e-6, Q / width / residue 1e-3, spacing 1e-4), the generated quantity names '
                    '(fit_quantities) and the refusals (degree 0, a line beyond the degree, more lines than maxima, '
                    'an expression other than one _re name). fano_fit of a skewed line on a sloping background (centre '
                    'and width 1e-6), and peak_search on it: position and width within 2 % of the width in at most 16 '
                    'runs, and its refusals (peak at the edge, two overlapping lines). error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_multi_peak_fits,
        max_wall_time=10.0),
    SelfTestCase(
        name='harmonic_probe_record',
        label='Harmonic probe record: per-frequency complex phasors and their xy series',
        description='CPU check of core.harmonic_probe (no model run): records out of frequency order, a repeated '
                    'frequency replaced (replace_same_frequency) or kept in record order, series <component>_re / '
                    '_im / _abs / _phase vs ascending frequency [Hz] rebuilding the phasors (round-off), units, and '
                    'a park of every value to host complex numbers keeping them, the refusals (missing component, bare '
                    'value for two components, frequency <= 0, vector '
                    'value, non-identifier name, recorded() before the first record). error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_harmonic_probe_record,
        max_wall_time=10.0),
    SelfTestCase(
        name='probe_rows_parking',
        label='Probe tables: device rows parked on the host',
        description='CPU check of core.monitors.ProbeRows (no model run; a numpy table parked as the gpu study loops '
                    'park device tables at chunk boundaries): 1500 rows (the table doubles), a park (device counter '
                    'rewound, the same launch kept), 700 rows, a second column, 3000 rows (doubles again), a park '
                    'refused below min_rows then done, 10 rows; every column read (whole, from inside a parked block, '
                    'device rows only) equals the recorded float32 values, times kept, and a numpy table is not '
                    'parked by default. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_probe_rows_parking,
        max_wall_time=10.0),
    SelfTestCase(
        name='expressions_complex',
        label='Expressions: complex intermediates, complex Bessel functions, real final values',
        description='CPU checks of model.expressions (no model run): imaginary literals, re / im / conj / arg / abs '
                    'of complex products, principal sqrt (sqrt(-4 + 0j) = 2j, sqrt(-3 - 4j) = 1 - 2j) while sqrt / '
                    'log of a negative real stay nan, a viscoelastic drag reference re(-6 pi a G X (1 + lam a + '
                    'lam^2 a^2 / 9)) with G = G0 (1 + 1j eta) + 1j w mu and lam = 1j w sqrt(rho / G) inlined vs '
                    'cmath, besselj / bessely / besseli / besselk / spherical_jn / spherical_yn (with derivative) of '
                    'a complex argument vs scipy.special (round-off), a Womersley profile re(1 - J0(alpha 1j^1.5 r) '
                    '/ J0(alpha 1j^1.5)) on a numpy array (float64 result), a float32 real array staying float32 '
                    '(real function table; also under ** 0.5 and ** 2), ** = pow with numpy semantics for real '
                    'operands ((-8)**(1/3) nan for a Python float and a numpy scalar, (-2)**2 = 4 exact, ** keeping '
                    'the real table) and the principal power of a complex base ((-8 + 0j)**(1/3) vs cmath, pow == '
                    '**), and the refusals: a complex final value (scalar, array, parameter; the message names '
                    're()), complex arguments of comparisons, floor, max and j0, a fractional spherical order, a '
                    'complex power compared. Also the units of voltage, current, power, pressure, minute and hour, '
                    'and a parameter named as one of them (refused). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_expressions_complex,
        max_wall_time=10.0),
    SelfTestCase(
        name='text_parameters',
        label='Parameters inside waveforms and netlists: values, sweeps, renames, refusals',
        description='CPU checks without a run of expressions in braces (Param.parameter_text, model.braced_text): PWL '
                    'and PULSE texts at two values of a parameter against the same text with numbers, a text without '
                    'braces unchanged (1m = 1e-3), a netlist whose own .param / .subckt parameters in braces stay '
                    'its own and whose comments are left alone; validation of an electric_currents_transient slab '
                    'swept over a switching time: sound, a PWL whose times do not increase at the second sweep value '
                    'only, a reused build, an unknown name; refusals of t, of a suffix behind the braces and of an '
                    'expression with a netlist parameter; a rename, also of a parameter whose name became a unit. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_text_parameters,
        max_wall_time=10.0),
    SelfTestCase(
        name='derived_global_expression',
        label="Derived values of operation 'expression': global evaluation of earlier derived values",
        description="A 1D heat slab (1 mm, 100 cells, uniform source Q_in, CPU, stationary) with Q_in swept over 1e8 "
                    "and 4e8 W/m^3: N_int = integral of heat_Q_ext and rho_int = integral of 1, then c_eff = "
                    "sqrt(N_int / rho_int) and c_ratio = c_eff**2 / Q_in of operation 'expression' (no fields, list "
                    'order). c_eff vs sqrt(Q_in) in the summary, its derived_error against reference sqrt(Q_in) and '
                    'per sweep value in the sweep table, c_ratio vs 1 (relative 1e-5: float32 field integrals); '
                    'study_sectors._recompute_value_expressions re-evaluates both from combined values; validation '
                    'refuses a later derived value, itself, an unknown name, a field, a coordinate, a selection and a '
                    'source. error = number of failed sub-checks, tolerance 0.',
        specs=_global_expression_specs,
        check=_check_global_expression,
        max_wall_time=30.0),
    SelfTestCase(
        name='quantum_gaussian',
        label='Quantum noise: linear open systems, spectra, FDT weights and Gaussian measures',
        description='CPU checks of quantum.gaussian / measures against closed forms (no model run): a detuned two-port '
                    'cavity keeps vacuum in the cavity and at the outputs, thermal inputs give n_th (one hot port n '
                    'kappa_2 / kappa), commutator identities (drift vs inputs, J-unitary outputs) and refusals '
                    '(unphysical covariance, negative kappa, undamped mode); a squeezed input through an empty '
                    'resonant cavity unchanged; unsymmetrised spectra of a rotating-wave thermal and a Brownian oscillator '
                    '(Brownian equilibrium (n + 1/2) I); eigen path vs batched solve on a hybridised three-mode system '
                    '(1e-8) and the solve fallback of a defective (critically damped) drift; the FDT classical limit '
                    '(x/2) coth(x/2) on both branches, sideband weights, zero temperature; squeezed-state extremes, '
                    'purity and the log negativity 2 r of a two-mode squeezed vacuum. Exact identities 1e-12, solves '
                    '1e-9. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_quantum_check('check_quantum_gaussian'),
        max_wall_time=10.0),
    SelfTestCase(
        name='quantum_optomechanics',
        label='Quantum noise: sideband cooling, ponderomotive squeezing, noise budget, bistable drive',
        description='CPU checks of quantum.optomechanics (no model run): resolved-sideband cooling (kappa / Omega = '
                    '0.1, g / kappa = 3e-3, C ~ 1) against the weak-coupling n_f, optical damping and self-energy '
                    '(1e-3: corrections 4 g^2 / kappa^2, Gamma / kappa ~ 2e-4), the red-sideband backaction limit '
                    '(kappa / 4 Omega)^2, the blue-detuned instability raised; ponderomotive squeezing at zero '
                    'detuning against the exact 1 + sin 2t Re K + sin^2 t (|K|^2 + T) and its optimum over the '
                    'angle, the noise budget imprecision x backaction = (SQL / 2)^2 with no cross term; displacement '
                    'sideband series of an uncoupled Brownian mode; the three roots of a bistable bare drive and the '
                    'effective-detuning round trip. Exact forms 1e-9. error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_quantum_check('check_quantum_optomechanics'),
        max_wall_time=10.0),
    SelfTestCase(
        name='quantum_dissipative_coupling',
        label='Quantum noise: motion that changes the optical linewidth (dissipative coupling)',
        description='CPU checks of quantum.optomechanics with MechanicalMode.linewidth_g0 (no model run): the '
                    'linearised drift of two vibrations changing a port and an absorption against central '
                    'differences of the classical equations of motion (1e-7), input-output commutators (1e-9), exact '
                    'optical damping, spring and occupation against the weak-coupling rates (1e-3), the one-port force '
                    'noise kappa [g + (Gamma / kappa)(Delta + W / 2)]^2 / (kappa^2 / 4 + (Delta + W)^2), its zero '
                    'heating rate at Delta = Omega / 2 for a purely dissipative coupling (occupation < 0.01 at '
                    'kappa = 10 Omega), zero change = the dispersive result, refusals (unknown or lossless channel, '
                    'bare detuning, NaN). '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_quantum_check('check_quantum_dissipative_coupling'),
        max_wall_time=10.0),
    SelfTestCase(
        name='quantum_transducer',
        label='Quantum noise: microwave-to-optical transducer (coupling, efficiency, added noise)',
        description='CPU checks of quantum.transducer (no model run): the vibration - circuit coupling from its '
                    'zero-point charge against the open / short frequencies (1e-10) and two strongly coupled '
                    'vibrations against the circuit equation (1e-9), the decay into a 50 Ohm line against the complex '
                    'resonance of the loaded circuit (1e-3); conversion efficiency eta_e eta_o 4 C_em C_om / (1 + C_em '
                    '+ C_om)^2 (1e-6) and bandwidth Gamma (1 + C_em + C_om) (2e-2) with a resonator, with a line and '
                    'from an OptomechanicalSystem; equal conversion both ways and commutators (1e-7) of two vibrations '
                    'of opposite sign; added noise of the vibration bath, the circuit loss (1e-6) and the wrong '
                    'optical sideband (1e-5); no light: no conversion; refusals. Tolerances uncalibrated. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_quantum_transducer,
        max_wall_time=10.0),
    SelfTestCase(
        name='quantum_counter_propagating',
        label='Quantum noise: light scattered backwards by running sound waves',
        description='CPU checks of quantum.counter_propagating (no model run): a wave with and one against the light, '
                    'of two frequencies, with light from one side, from both sides and on a split resonance, against '
                    'the operator equations written out in the test (quanta, light out, 1e-6), commutators (1e-9), '
                    'the threshold bracketed; closed forms for kappa / Omega = 100 and 0.1 (damping, quanta, height '
                    'of the lines, threshold, 2e-3); one quantum per photon below the laser frequency, area of a '
                    'line, no light from vacuum, thermal quanta without light, equal and opposite effects without a '
                    'flow; a pair coupled by an uneven rim: its two lines at the mean -+ sqrt(D^2 + S^2) / 2 (1e-6), '
                    'quanta and light out against the equations, areas; refusals. error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_check_quantum_counter_propagating,
        max_wall_time=10.0),
    SelfTestCase(
        name='quantum_photothermal',
        label='Quantum noise: heat of the absorbed light that pushes the waves',
        description='CPU checks of quantum.photothermal (no model run): without heat the numbers of the radiation '
                    'pressure model (1e-8); one wave with a late and with an early heat force: damping, spring, '
                    'occupation and noise of the absorption against the closed forms (1e-2), commutators (1e-12), the '
                    'onset bracketed; two close waves in strong light against the loop equation in exp(+j omega t) '
                    '(1e-8); the steady amplitude of a self-oscillation against the equations in time (2e-2); running '
                    'waves in light from one side against heat_gain (1e-2); refusals. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_quantum_photothermal,
        max_wall_time=10.0),
    SelfTestCase(
        name='quantum_squeezing',
        label='Quantum noise: parametric, two-mode and Kerr squeezing, loss, quantum-limited sensing',
        description='CPU checks of quantum.parametric / sensing (no model run): DPO output spectra (escape and '
                    'detection efficiency 0.9) against 1 -+ eta 4 sigma / ((1 +- sigma)^2 + (2 f / linewidth)^2), its '
                    'optimal angle, thresholds raised (sigma_th = sqrt(1 + (2 Delta / kappa)^2)); a resonant two-port '
                    'cavity as a beam splitter of a squeezed input, losses in series; two-mode squeezing (X_s - X_i, '
                    'P_s + P_i, Duan, log negativity ln(1 + sigma)); a detuned Kerr mode and a four-wave-mixing pair '
                    'equal to the DPO / two-mode forms; the Fisher rate of a Gaussian beam displacement (4 N / w^2), '
                    'a split detector at 2 / pi (1e-3, 400 pixels), homodyne and squeezed gains. Exact forms 1e-9. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_quantum_check('check_quantum_squeezing'),
        max_wall_time=10.0),
    SelfTestCase(
        name='quantum_feedback',
        label='Quantum noise: conditional states, feedback cooling, levitated-particle closed forms',
        description='CPU checks of quantum.feedback / levitated (no model run): Riccati conditional covariances of a '
                    'homodyned cavity and of a free oscillator with an unmonitored force (closed forms, 1e-7), static '
                    'P feedback (exact Lyapunov form, 1e-9), cold damping through the derivative filter vs the '
                    'rotating-wave n at the optimum (1e-2 on n + 1/2) reaching (1 / sqrt(eta) - 1) / 2 with its '
                    'realised damping (3e-3), the levitated conditional state (exact and rotating-wave), the '
                    'equilibrium n_th + Gamma_rec / Gamma_gas, dipole detection hemispheres summing to 1, the total '
                    'recoil heating, and optomechanical cold damping through the cavity (damping Gamma_m + Gamma_fb '
                    '(cos phi - e sin phi), readout phase atan(2 Omega / kappa); feedback cools, conditional below), '
                    'the same law with a warning at phi = 63 deg and the refusal of a quadrature without motion. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_quantum_check('check_quantum_feedback'),
        max_wall_time=10.0),
    SelfTestCase(
        name='circuit_bistability',
        label='Phononic circuits: Kerr resonator bistability onset and hysteresis turning points',
        description='CPU checks of circuit.resonators / network (no model run) on a 400 MHz Duffing mode (Q 2e4 '
                    'intrinsic and external, reflection port): the closed-form onset Delta_c = sqrt(3) kappa / 2, P_c '
                    '= kappa^3 / (3 sqrt(3) |K| kappa_e) (1e-12; side port 2 P_c), bracketed by root counting at '
                    'sqrt(3) (1 -+ 1e-4) (fold powers there within 5e-4 of P_c); turning points at d = 3 and 5 '
                    '(quadratic vs the u+- form 1e-9, root-count bisection 1e-9), fold detunings at 2 P_c (quartic, '
                    'bisection 1e-9); network continuation along power and frequency (folds 1e-8, the middle branch '
                    'alone unstable, points on the cubic 1e-9, reflection = -1 + kappa_e chi); RK4 up / down power '
                    'sweeps settling on the lower / upper branch (1e-6, points >= 3 % from a fold) with the jumps at '
                    'the folds; the softening mirror; the Duffing conversion K = 2 kappa_b / (m omega0) against '
                    'physics.mechanics.duffing critical_drive_force / critical_amplitude and scaled_response_roots '
                    '(1e-9); refusals. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_circuit_check('check_circuit_bistability'),
        max_wall_time=10.0),
    SelfTestCase(
        name='circuit_resonator_time',
        label='Phononic circuits: a Kerr resonator with two ports in time, with thermal noise',
        description='CPU checks of circuit.resonators / resonator_dynamics (no model run): KerrResonator from a '
                    'resonance_table row (rates of named ports, f = f0 (1 + c a^2), refusals of an unsplit loss, rates '
                    'in Hz, NaN), two unequal ports against a CircuitNetwork (1e-10) and the power balance (1e-12); '
                    'a side mode between two weak reflectors (a Circuit): the resonator of its fitted Fano line has '
                    'its |S| (1e-7), with every background conserving power (1e-12); '
                    'ring-up and ring-down of a linear mode against the closed form (1e-12), a drive of turning phase '
                    'against a detuned one and RK4 (1e-4), a pulse that switches the lower state to the upper one; '
                    'mean thermal energy k_B T and the correlation exp(-kappa t / 2 - j Delta t) (2e-2, standard error '
                    '4e-3); the share of upper states lost in 60 / kappa against 2e4 runs of a stochastic Heun scheme '
                    '(4 standard errors). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_circuit_check('check_circuit_resonator_time'),
        max_wall_time=10.0),
    SelfTestCase(
        name='circuit_network',
        label='Phononic circuits: coupled resonators, ports, junctions, delay lines, line fits, time domain, noise',
        description='CPU checks of circuit.network / resonators (no model run): port and even / odd bus couplers '
                    'and the in-line two-port equal to KerrResonator.scattering, a lossless three-mode network with '
                    'a delay line unitary, the lossy one passive and reciprocal (1e-10: eps x Q), Newton outputs equal '
                    'to S; two side-coupled resonators joined by a lossy guide against the Redheffer cascade (1e-10); '
                    'delay / dispersion / transfer recovered from a guide S21 (1e-9, dispersion 1e-6); resonance '
                    'fits of exact lines (complex side with background, Fano phase and delay; |S|^2 side, reflection '
                    'in both regimes, inline: 1e-7); time domain with the delayed history settling on S (1e-8) '
                    'and on the Newton state of a Kerr mode behind the line (1e-8); two splitters as a Mach-Zehnder '
                    'interferometer (1e-12), a lossless network with a coupler and a mirror unitary (1e-10), a diode '
                    'that passes one way, direct joins in time (1e-8); the noise of a network with a diode and a lossy '
                    'line against its damping (1e-10) and <a a^dag> = k_B T, also with a delay (5e-2, standard error '
                    '7e-3); two runs at once against KerrResonator.evolve (1e-4); refusals. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_circuit_check('check_circuit_network'),
        max_wall_time=10.0),
    SelfTestCase(
        name='circuit_envelope',
        label='Phononic circuits: nonlinear Schrodinger envelopes and solitons along a guide',
        description='CPU checks of circuit.envelope (no model run): the CW Kerr wavenumber shift delta k = gamma P = '
                    '-K_l P / v_g^2 of a frequency shift K_l per line energy and the dispersion phase beta2 Omega^2 / '
                    '2 (1e-12), loss exp(-alpha z) (1e-12); a fundamental sech soliton (beta2 = -5e-20 s^2/m, gamma = '
                    '0.1 1/(W m), T0 = 2 ns, 1024 points over 40 T0) over 5 L_D in 1000 steps keeping shape and peak '
                    'power and taking the phase exp(j sign(beta2) z / (2 L_D)) (1e-4), split-step order 2 (1.6-2.4 '
                    'between 500 and 1000 steps); an N = 2 soliton back at z0 = pi L_D / 2 in 2000 steps (2e-3 of '
                    'its peak power); bright solitons refused for beta2 gamma > 0. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_circuit_check('check_circuit_envelope'),
        max_wall_time=10.0),
    SelfTestCase(
        name='circuit_pulse_propagation',
        label='Short pulses along a guide: dispersion, Raman shift, steepening, two-photon absorption, carriers',
        description='CPU checks of circuit.pulse_propagation (no model run): an N = 1.5 pulse with loss against the '
                    'split step of circuit.envelope (1e-4) and the fundamental soliton over 2 L_D (1e-6); third-order '
                    'dispersion of one line (1e-10) and the mean delay beta3 L / (4 T0^2) of a Gaussian (1e-8), a '
                    'cubic k(omega) recovered from a table (1e-7) and light outside the table reported; two-photon '
                    'absorption P0 / (1 + r P0 z) with its phase (1e-7); carriers behind a sech pulse (1e-3), their '
                    'loss and index (1e-5); steepening P(T) = P0(T - 3 gamma tau_s P z) without dispersion (1e-5); '
                    'the Raman shift of a soliton -8 |beta2| T_R z / (15 T0^4) (1 %); photon number with Raman and '
                    'shock, energy without Raman (1e-7); the dispersive wave of a soliton at its phase-matched '
                    'frequency (4 %); shot noise; refusals. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_circuit_check('check_pulse_propagation', 'selftests_pulses'),
        max_wall_time=60.0),
    SelfTestCase(
        name='circuit_second_harmonic_pulses',
        label='Pump and second-harmonic pulses along a guide: depletion, walk-off, poling',
        description='CPU checks of circuit.pulse_propagation.propagate_second_harmonic (no model run): matched pulses '
                    'against P tanh^2(kappa sqrt(P) z) at every instant (1e-7); weak conversion with walk-off, '
                    'mismatch and dispersion against sinc(D L / 2) line by line (5e-6); ten poled domains against 2 / '
                    'pi of the matched amplitude (5e-6); energy and photon number N_1 + 2 N_2 with everything on '
                    '(1e-7); refusals. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_circuit_check('check_second_harmonic_pulses', 'selftests_pulses'),
        max_wall_time=30.0),
    SelfTestCase(
        name='soft_limits',
        label='Soft parameter limits, steps longer than a time step, order of uncoupled physics',
        description='CPU checks (no model run) of a parameter with the soft range 1..10 above the limit 0: values '
                    'inside it pass, 0.5 is valid but refused by default and, overridden, reported once with its '
                    'consequence, -1 stays refused; a parameter without a soft range is unchanged. The runner with a '
                    'step of 3 above a limit of 2 refuses an explicit solver, warns for an implicit one and accepts a '
                    'sub-stepping one. Of three uncoupled solvers, the one that takes whole chunks runs alone and the '
                    'other two alternate tick by tick. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_soft_limits,
        max_wall_time=10.0),
    SelfTestCase(
        name='thin_film_coherent',
        label='Thin films: Fresnel, Airy films, antireflection, Bragg mirror, energy balance, ellipsometry, GDD',
        description='CPU checks of the thin_film transfer-matrix solver on coherent stacks (no model run): one '
                    'interface against the Fresnel coefficients (r, t for s and p, 0-85 deg), the Brewster zero of '
                    'r_p, total internal reflection (|r| = 1, T = 0, complex-angle phases), a metal substrate; one '
                    'film against the Airy formula (frustrated total reflection across an air gap, an absorbing film, '
                    'a metal film) with T; 1 mm of metal and a 100 um evanescent gap without overflow (T = 0, the '
                    'first interface r); a quarter-wave antireflection layer (R < 1e-24); an 8-pair Bragg mirror '
                    'against ((n_a n_L^2N - n_s n_H^2N) / (n_a n_L^2N + n_s n_H^2N))^2; R + T + sum A = 1 for a '
                    'lossy five-layer stack over 400-1600 nm x 0-85 deg (also from a prism past its critical '
                    'angles), the absorbed-power profile integrated per layer (40-point Gauss-Legendre, 1e-9) and '
                    '|E_y|^2 continuous; psi = 45 deg, Delta = 180 / 0 deg below / above Brewster, a metal against '
                    'Fresnel; group delay and GDD of r and t of one film (central differences, 1e-6) against the '
                    'exact Airy derivatives. Closed forms 1e-12. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_thin_film_check('check_thin_film_coherent'),
        max_wall_time=10.0),
    SelfTestCase(
        name='thin_film_incoherent',
        label='Thin films: incoherent thick layers, coated slabs, library indices, refusals',
        description='CPU checks of the thin_film solver with incoherent layers (no model run): a 1 mm lossless slab '
                    'against 2 R1 / (1 + R1) and (1 - R1) / (1 + R1) per polarisation (0-70 deg) and against the '
                    'coherent slab averaged over 64 thicknesses of one fringe (1e-10); a weakly absorbing slab (k = '
                    '1e-4) against the multiple-reflection sum (1e-6: interface terms of order k / n neglected); an '
                    'antireflection-coated slab (R = 0.04, T = 0.96; both faces coated: R = 0); R + T + sum A = 1 '
                    'for a mixed lossy stack with two incoherent layers (also from a prism) and its absorbed-power '
                    'profile per layer; library indices (silica / silicon model data, the gold table interpolated, '
                    "the gold Drude pole at 1.55 um ~ -116 - 10.6j, 'auto' refusing a table covering only part of "
                    'the wavelengths, anisotropic and unknown materials refused) and refusals (gain, absorbing '
                    'ambient, grazing incidence, negative thickness, psi / group delay of incoherent stacks); an '
                    'ambient with k / n = 7e-5 (up to 1e-3 allowed) gives the real-index amplitudes and warns once; '
                    'media without an absorption that holds warn (a real number, silica at 800 nm). '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_thin_film_check('check_thin_film_incoherent'),
        max_wall_time=10.0),
    SelfTestCase(
        name='library_dispersive_materials',
        label='Library materials: dispersion of silicon, silica and silicon nitride; variants with absorption',
        description='CPU checks of the entries silicon_dispersive, silica_dispersive and silicon_nitride_dispersive '
                    '(no model run): the permittivity of the merged library data and its poles (complex_permittivity, '
                    'as the frequency-domain solvers read it) against the published formula over 1.2-1.7 um (index to '
                    '1e-6 for silica and nitride; silicon, one oscillator matched at 1.55 um, to 1.2e-3, to 1e-4 over '
                    '1.45-1.7 um and to 1e-6 at 1.55 um) and at the ends of the '
                    'range each description states; imaginary part exactly 0; background permittivity >= 1 and every '
                    'pole value >= 0; index and group index against independent numbers: silicon 3.5167 / 3.4757 / '
                    "3.4653 at 1.2 / 1.55 / 1.7 um (tabulated values of Li's formula at 293 K) and n_g 3.599, silica "
                    'n_d 1.4585 (glass catalogues), n 1.4440 and n_g 1.4626 at 1.55 um, nitride 1.9963 and 2.0396 '
                    '(formula evaluated by hand). Variants (silicon_nitride_annealed and others): the absorption of a '
                    'plane wave at 1.55 um against the number of the source in 1/m (1e-3), every other property that '
                    'of the parent, list order, refusals. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_materials_check('check_dispersive_materials'),
        max_wall_time=10.0),
    SelfTestCase(
        name='library_elastic_data',
        label='Material library: crystal, averaged and orthotropic elastic data, strengths',
        description='CPU checks of the library data (no model run): every crystal stiffness positive definite; the '
                    "Young's modulus of silicon 130 GPa along <100>, 169 GPa along <110> and 188 GPa along <111>, "
                    'read along the axes of a (100) and a (111) wafer turned by their Euler angles (1 %); the Zener '
                    'ratios of silicon, germanium and gallium arsenide (0.02); the isotropic constants of silicon, '
                    'germanium, GaN, AlN and 4H-SiC against the Hill average of their crystal (2 % and 0.01); the '
                    'engineering constants of the orthotropic FR-4 boards back from their c_ij (1e-12); youngs_modulus '
                    'with a poisson_ratio in range, complete thermal dicts and no strength among the model properties '
                    'for every entry. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_materials_check('check_elastic_and_strength_data'),
        max_wall_time=10.0),
    SelfTestCase(
        name='library_film_data',
        label='Material library: superfluid helium-4 and helium film data',
        description='CPU checks of the library data (no model run): superfluid fraction (1.5e-3), entropy (3 %, '
                    'against fountain-pressure measurements), surface tension, vapour pressure (2e-3) and latent heat '
                    '(5e-4) of liquid helium-4 against rows of the Donnelly and Barenghi tables; the vapour pressure '
                    'against the ITS-90 formula (0.5 mK); Clausius-Clapeyron below 0.6 K (1e-3); the entropy against '
                    'that of phonons at 5 mK and 0.1 K (1 % and 3 %); limits at 0 K, continuity, refusal outside '
                    '0-2.17 K; the entry helium_4 against these functions at 1 K; the helium film coefficients '
                    'alpha_vdw and their unit conversion; the T^3 specific heat of silicon. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_materials_check('check_film_data'),
        max_wall_time=10.0),
    SelfTestCase(
        name='quantum_well_bands',
        label='Quantum wells: subbands, in-plane hole mass, valence mixing, strain, Stark shift',
        description='CPU checks of quantum_well.solve_bands (no model run): hard-wall electron levels n^2, also with '
                    'the energy-dependent mass, E (1 + a E) = E_n (1e-4); every bound electron, heavy- and light-hole '
                    'level at k = 0 of a finite well with other masses in the barrier against the '
                    'transcendental equation with masses 1 / (g1 -+ 2 g2) (1e-4); the heavy-hole '
                    'in-plane mass of the hard-wall well against second-order perturbation theory, g1 + g2 - (192 '
                    'g3^2 / pi^2) sum (1e-3); both 2x2 hole blocks at k = 0.8 1/nm against the 4x4 Hamiltonian '
                    'projected from X, Y, Z functions with the same operator ordering, for a symmetric stack and an '
                    'asymmetric one in a field (1e-8 eV); strained band edges and gap shift; Stark shift of the '
                    'hard-wall well, -(15 - pi^2) / (24 pi^4) m (e F)^2 L^4 / hbar^2 at two fields (1e-2); InGaAs '
                    'parameters 11.01 / 4.18 / 4.84, 0.043, the 1.3 um quaternary, the 39 % conduction band share; '
                    'refusals. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_quantum_well_check('check_quantum_well_bands'),
        max_wall_time=20.0),
    SelfTestCase(
        name='quantum_well_gain',
        label='Quantum wells: quasi-Fermi levels, absorption steps, transparency, emission, InGaAs / InP range',
        description='CPU checks of quantum_well.GainModel (no model run) on a hard-wall well with uncoupled parabolic '
                    'holes: quasi-Fermi levels from the 2D density of states (1e-6), absorption of the empty well '
                    'above the heavy- and light-hole steps against e^2 s m_r / (2 n eps0 c hbar L E) with the '
                    'strengths 1/2 + 1/6 (TE) and 0 + 2/3 (TM) of E_P (1e-4), gain zero at the quasi-Fermi separation '
                    'with the right signs around it, r_sp against gain / (1 - exp((E - dF) / k T)) with the photon '
                    'mode density (1e-6), its integral against the k sum of the rate (5e-3); the index change of a '
                    'Lorentz oscillator by the Kramers-Kronig sum (1e-3). A 7 nm In(0.53)Ga(0.47)As / InP well at 3e24 '
                    '1/m^3 as a range check only: peak TE gain 5e4-6e5 1/m between 1.45 and 1.62 um, transparency '
                    'density 0.5-2.5e24 1/m^3, R_sp / N^2 2e-17-5e-16 m^3/s, linewidth-enhancement factor 0.5-10, TM '
                    'below TE; the differential gain against neighbouring densities (15 %); a uniform-mode '
                    'confinement factor; refusals. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_quantum_well_check('check_quantum_well_gain'),
        max_wall_time=30.0),
    SelfTestCase(
        name='laser_lumped',
        label='Laser rate equations: threshold, slope, chirp, relaxation oscillation',
        description='CPU checks of laser.LumpedLaser (no model run): threshold current q V R(N_th) / eta_i with N_th = '
                    'N_tr exp(g_th / g_0), light eta_i (h nu / q) alpha_m / (alpha_m + alpha_i) (I - I_th) and its '
                    'split over unequal facets (1e-6); photon and carrier balance below, at and above threshold with '
                    'spontaneous emission and compression (1e-9); static shift alpha_H epsilon S / (4 pi tau_p); a '
                    '1e-4 current step against the exponential of the linearised matrix (3e-3) and its final '
                    'frequency; resonance sqrt(v_g g_N S / tau_p) / 2 pi and damping v_g g_N S + dR/dN (1e-6), 3 dB '
                    'bandwidth; tabulated gain; refusals. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_laser_check('check_laser_lumped'),
        max_wall_time=20.0),
    SelfTestCase(
        name='laser_noise',
        label='Laser rate equations: intensity noise and linewidth',
        description='CPU checks of laser.LumpedLaser.small_signal and transient(noise=True) (no model run): integral '
                    'of the relative intensity noise against the covariance of the linear system (2e-3), linewidth '
                    'against the Schawlow-Townes-Henry formula (1e-3), mean, variance and (with numba) phase diffusion '
                    'of one seeded Langevin run with loose statistical tolerances (400 ns with numba, 40 ns without). '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_laser_check('check_laser_noise'),
        max_wall_time=30.0),
    SelfTestCase(
        name='laser_waves_linear',
        label='Travelling-wave laser: cavity and grating thresholds, gain bandwidth, stopband',
        description='CPU checks of laser.TravellingWaveLaser with light too weak for the carriers (no model run): a '
                    'pulse in a Fabry-Perot cavity at the gain (1 / 2 L) ln 1 / (R_1 R_2) + alpha_i leaves after 1, 3, '
                    '5 passes with equal power and nothing between (threshold, mode spacing v_g / 2 L; 1e-8), turned '
                    'by alpha_H / 2 x excess gain x 2 L; amplifier gain exp(Gamma g L) (1e-8) and half its logarithm '
                    'at half the gain bandwidth (5e-3); Bragg reflection tanh^2(kappa L) (1e-3); a quarter-wave-'
                    'shifted grating with kappa L = 2 neither grows nor decays at the gain of its characteristic '
                    'equation (5e-3); refusals. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_laser_check('check_laser_waves_linear'),
        max_wall_time=30.0),
    SelfTestCase(
        name='laser_waves_lasing',
        label='Travelling-wave laser against rate equations, grating laser',
        description='CPU checks of laser.TravellingWaveLaser above threshold (no model run): a cavity with facets of '
                    '90 % against the rate equations, steady power (1e-2) and the response to a 5 % current step '
                    '(0.1), photon balance (1e-9); a quarter-wave-shifted grating laser with spontaneous emission: '
                    'slope efficiency (0.15), equal facet powers, frequency near the middle of the stopband; the numba '
                    'and numpy time loops against each other. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_laser_check('check_laser_waves_lasing'),
        max_wall_time=60.0),
    SelfTestCase(
        name='laser_from_gain_map',
        label='Laser from a layer stack: InGaAs / InP wells to a light-current curve',
        description='CPU checks of laser.diode_from_gain_map on the gain map of a 7 nm In(0.53)Ga(0.47)As / InP well '
                    '(no model run): ranges of threshold current, wavelength and spontaneous factor for the gain peak '
                    'and for a fixed wavelength; the gain at threshold (1e-9); the spontaneous emission into one mode '
                    'against Gamma v_g g n_sp with n_sp from the quasi-Fermi separation (2e-2); output at twice the '
                    'threshold current (1e-2). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_laser_check('check_laser_from_gain_map'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_link_signals',
        label='Optical link: bit sequences, Gray code, edges and low-pass filters',
        description='CPU checks of photonic_link.signals (no model run): sequences of order 7 to 15 follow their '
                    'polynomial, repeat after 2^n - 1 bits, hold 2^(n - 1) ones and have the autocorrelation -1; Gray '
                    'pairs; linear and raised-cosine edges; half power at the bandwidth of the three responses, 45 deg '
                    'lag of one pole, delay 2.114 / (2 pi B) of the Bessel-Thomson filter. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_signals'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_link_modulators',
        label='Optical link: Mach-Zehnder and microring modulators',
        description='CPU checks of photonic_link.modulators (no model run): cos^2 transfer and its complement, chirp '
                    'exp(-j phi / 2) of a single drive, extinction 1 / (2 s - 1)^2 of uneven couplers, response of '
                    'sqrt(1/2) and -45 deg at the electrical bandwidth; the ring against circuit.ring_all_pass and '
                    'ring_add_drop within 20 GHz of a resonance (1e-3, drop power 1e-2), its static limit (1e-10), '
                    'its response to a 1 MHz shift at 20 GHz against the linearised mode equation (1e-3), energy '
                    'balance under a strong drive (2e-3); refusals. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_modulators'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_link_propagation',
        label='Optical link: fibre and S-parameter blocks in the time domain',
        description='CPU checks of photonic_link.propagation (no model run): the complex field of a Gaussian pulse '
                    'behind 20 km of dispersive fibre (1e-9), its delay by the dispersion slope, 4 dB of loss, Kerr '
                    'phase gamma P L_eff (1e-10), a fundamental soliton over one dispersion length (5e-3); delay, loss '
                    'and phase of a guide from an S-parameter table and from a function (1e-6), a ring as a table '
                    'against the function (1e-3) and against the time-domain ring at rest (3e-3); refusal of a table '
                    'that is too narrow, too coarse or conjugate; change of the time grid. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_propagation'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_link_receiver',
        label='Optical link: shot, thermal and laser noise',
        description='CPU checks of photonic_link.receiver and continuous_wave (no model run): variance of shot, '
                    'relative intensity and thermal noise behind one pole, 2 q I + RIN I^2 + i_n^2 times B atan(f_N / '
                    'B) (2e-5), behind detector and receiver poles in series, and behind a step of the light; drawn '
                    'against computed noise (8 %), intensity and phase noise of the laser (2 %). error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_receiver'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_link_errors',
        label='Optical link: bit error rates of ideal two- and four-level signals',
        description='CPU checks of photonic_link.eye (no model run): estimated rate 1/2 erfc(Q / sqrt 2) at Q = 2 and '
                    '7 and its logarithm at Q = 50, noise that differs between the levels, interference of the '
                    'previous symbol, four Gray-coded levels, 3/4 T(d) + 1/2 T(3 d) - 1/4 T(5 d); the counted rates of '
                    '5e4 and 1e5 bits hold them within their confidence interval; bound without errors, delay and '
                    'polarity of a shifted signal, extinction ratio, eye histogram, refusals. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_errors'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_link_complete',
        label='Optical link: laser, modulator, fibre and detector to an eye diagram and bit error rate',
        description='CPU checks of a 10 Gb/s link (no model run): laser.LumpedLaser with noise, push-pull '
                    'Mach-Zehnder, 10 km of fibre and a receiver with a 7.5 GHz Bessel-Thomson filter: extinction '
                    'ratio (1 + s) / (1 - s) (0.1), fibre loss, estimated error rate near that of Q = 2.5 and inside '
                    'the confidence interval of 24600 counted bits, eye histogram and opening, rates falling with the '
                    'received power. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_complete'),
        max_wall_time=60.0),
    SelfTestCase(
        name='photonic_link_verilog_a_parts',
        label='Optical link: Verilog-A text of a phase shifter, coupler and photodiode',
        description='CPU checks of photonic_link.verilog_a (no model run, no circuit simulator): the written text is '
                    'read and solved by an evaluator of the emitted subset (declarations, balanced blocks and no '
                    'reserved words included). Phase shifter with tables: optical transmission against PhaseSection '
                    'behind series resistance and leakage (1e-9), admittance against R and C(V) (1e-6), end slope of '
                    'the phase, end loss and end capacitance beyond the table with its report; polynomial laws and a '
                    'first-order response; a Mach-Zehnder of two couplers and two sections against MachZehnder (1e-9); '
                    'photocurrent and admittance of a photodiode; refusals. error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_verilog_a_parts', 'selftests_verilog_a'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_link_verilog_a_ring',
        label='Optical link: Verilog-A text of a microring modulator',
        description='CPU checks of photonic_link.ring_modulator_verilog_a (no model run, no circuit simulator) with '
                    'the evaluator of photonic_link_verilog_a_parts: steady through and drop light over the voltage '
                    'and at another resonance_offset against RingModulator.transmission (1e-8), modulation of both '
                    'ports at 20 GHz behind series resistance and capacitance against RingModulator.outputs in time '
                    '(1e-3), a far resonance refused. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_verilog_a_ring', 'selftests_verilog_a'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_link_electrode',
        label='Travelling-wave electrode: electro-optic response and bandwidth',
        description='CPU checks of photonic_link.travelling_wave (no model run): propagation, impedance, index and '
                    'loss of a distortionless line; matched line with velocity mismatch |sin x / x|, x = omega (n_RF - '
                    'n_g) L / 2c, its 3 dB electro-optic bandwidth at x = 1.39156 and the length for it; loss alone '
                    '(1 - e^(-a L)) / (a L), S21 = -6.41 dB at that bandwidth; open, shorted, mismatched and inductive ends '
                    'with a loaded lossy line against the quadrature of the two line waves along the light (1e-9). '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_electrode', 'selftests_travelling_wave'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_link_loaded_line',
        label='Travelling-wave electrode: line loaded by junctions',
        description='CPU checks of photonic_link.travelling_wave (no model run): S parameters of a line with a series '
                    'R C load once per period against the product of the chain matrices of 40 and 80 sections (1e-9), '
                    'the mean junction voltage along the light against the sum over the sections (second order in the '
                    'period), the continuous load against 4000 sections (1e-4), a tabulated load, refusals. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_loaded_line', 'selftests_travelling_wave'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_link_electrode_in_time',
        label='Travelling-wave electrode: filter of a phase section',
        description='CPU checks of photonic_link (no model run): a phase section behind a matched lossless electrode '
                    'slower and faster than the light gives the moving average of the drive over the walk-off time '
                    '(1e-9); a drive beyond the band of the line table and a table of the other sign convention are '
                    'refused; a tabulated second-order response against its formula (1e-3). error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_electrode_in_time', 'selftests_travelling_wave'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_link_electrode_verilog_a',
        label='Travelling-wave electrode: rational fit and Verilog-A text',
        description='CPU checks of photonic_link.rational and electrode_section_verilog_a (no model run, no circuit '
                    'simulator): the fit finds the two poles of a second-order response; port transfer and input '
                    'admittance of a loaded electrode within the stated error, the admittance passive up to 10 THz; '
                    'the written text, read by the evaluator of photonic_link_verilog_a_parts, against the fits at DC '
                    '(1e-9) and at three frequencies (1e-5); refusals. error = number of failed sub-checks, tolerance '
                    '0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_electrode_verilog_a', 'selftests_travelling_wave'),
        max_wall_time=60.0),
    SelfTestCase(
        name='photonic_link_line_matrices',
        label='Travelling-wave electrode: conductor matrices to one mode',
        description='CPU checks of photonic_link.line_extraction (no model run): coplanar and differential modes of '
                    'three conductors from impedance and admittance matrices, with a connected and a floating shield '
                    '(1e-9), index and dielectric loss of a line from two capacitances, refusals. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_link_check('check_link_line_matrices', 'selftests_travelling_wave'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_link_line_from_fields',
        label='Travelling-wave electrode: line parameters of a solved coaxial cross-section',
        description='magnetic_fields_ac (impedance_matrix) and electric_currents_ac (admittance_matrix, thickness 2 m) '
                    f'of one copper coax on P2 triangles of {_COAX_ELEMENT * 1e6:g} um at 2 and 20 GHz, reduced by '
                    'photonic_link.line_from_fields: R and L against the Bessel functions of core and shield plus mu0 '
                    '/ 2 pi ln(b / a), G and C against 2 pi eps / ln(b / a), gamma and Z_c (1e-2: chords of the '
                    'circles 0.3 %). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {'run': _coaxial_section_spec()},
        check=_check_line_from_fields,
        max_wall_time=120.0),
    SelfTestCase(
        name='photonic_circuit_file',
        label='Photonic circuits: file, problems and their places',
        description='CPU checks of photonic_circuit (no model run): a saved circuit loads unchanged, relative '
                    'S-parameter files and expressions resolve, a file part equals the guide it was written from '
                    '(1e-6), renaming keeps every reference, a wrong format, version, key or type is refused, and a '
                    'circuit with ten mistakes reports each at its place. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_file'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_circuit_spectrum',
        label='Photonic circuits: Fabry-Perot and ring spectrum',
        description='CPU checks of photonic_circuit.spectrum (no model run): transmission and reflection of two '
                    'reflectors around a lossy guide, t1 t2 g / (1 - r1 r2 g^2), and the ring |(t - a) / (1 - t a)|^2 '
                    'between a laser and a receiver (1e-8). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_spectrum'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_circuit_reflections',
        label='Photonic circuits: light in both directions',
        description='CPU checks of photonic_circuit.link (no model run): constant light between two reflectors against '
                    'the Airy formula, a driven phase modulator and a driven ring modulator between reflectors against '
                    'the sum over 40 round trips, all as complex fields (1e-8); light returned through an isolator and '
                    'its warning. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_reflections'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_circuit_one_way',
        label='Photonic circuits: without reflections the one-way link',
        description='CPU checks of photonic_circuit.link (no model run): laser, Mach-Zehnder, fibre and receiver equal '
                    'the chain of photonic_link in field, signal and noise (1e-8) and error rate, in one iteration; a '
                    'ring modulator with drop port lit from either side of its bus. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_one_way'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_circuit_ring_eye',
        label='Photonic circuits: sign of the eye behind a ring',
        description='CPU checks of photonic_circuit.link (no model run): light on either side of the resonance of a '
                    'ring modulator gives eyes of opposite signs, a receiver that expects the other sign reads 1 minus '
                    'the error rate (1e-12), and check_circuit finds a filtered drive that leaves the table of a '
                    'modulator. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_ring_eye'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_circuit_variation_correlation',
        label='Photonic circuits: correlated variation over a chip',
        description='CPU checks of photonic_circuit.variation (no model run): variance of the phase between two arms '
                    'against 2 (k L)^2 (spatial^2 (1 - rho) + local^2) for both correlation functions (4000 chips, '
                    '12 %), no change by what both arms share, covariance of a field over four places (20000 chips, '
                    '5 %). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_variation_correlation', 'selftests_variation'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_circuit_variation_runs',
        label='Photonic circuits: all random chips at once against single runs',
        description='CPU checks of photonic_circuit.batch (no model run): a circuit that varies one component of every '
                    'type, with reflections, loose and external ports: transmissions equal those of single runs of the '
                    'same values (1e-8 dB); a grid of two parameters likewise. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_variation_runs', 'selftests_variation'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_circuit_variation_statistics',
        label='Photonic circuits: resonance shift, yield and corners',
        description='CPU checks of photonic_circuit.variation (no model run): resonance of a ring at corners against '
                    'lambda / (1 - dn / n_g) (1e-3 of the shift), yield of a normal loss against the normal '
                    'distribution, sensitivity, envelope, repeated seed, a data link at corners. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_variation_statistics', 'selftests_variation'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_circuit_variation_problems',
        label='Photonic circuits: variation in the file, failed chips, refusals',
        description='CPU checks of photonic_circuit.variation (no model run): the file keeps the variation, renaming '
                    'follows it, chips with a coupling above 1 are counted and named, wrong settings are refused at '
                    'their place. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_variation_problems', 'selftests_variation'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_circuit_temperature_shift',
        label='Photonic circuits: component temperatures and what they change',
        description='CPU checks of photonic_circuit.temperature (no model run): a ring on a warmer chip against its '
                    'closed form (1e-8) and lambda (dn/dT) dT / n_g, a heater in one arm of an interferometer with '
                    'heat into the other, laser line and power, modulator phase and responsivity at a temperature. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_temperature_shift', 'selftests_temperature'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_circuit_temperature_network',
        label='Photonic circuits: heat between components',
        description='CPU checks of photonic_circuit.temperature (no model run): heat through the substrate against '
                    '1 / (2 pi k d), a sum of images (1e-7) and between its two series, three phase shifters against '
                    'temperatures by hand, thermal resistances no body can have, missing and equal places. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_temperature_network', 'selftests_temperature'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_circuit_temperature_tuning',
        label='Photonic circuits: heater powers for given phases',
        description='CPU checks of photonic_circuit.tuning (no model run): powers of three heaters that warm each '
                    'other restore the spectrum of a circuit on a warmer chip (1e-6) and are the lowest of all whole '
                    'turns, a ring moved to a wavelength, refusals. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_temperature_tuning', 'selftests_temperature'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_circuit_temperature_variation',
        label='Photonic circuits: varied temperatures, files',
        description='CPU checks of photonic_circuit.variation (no model run): random chip temperature, heater power, '
                    'thermal resistance and change per kelvin, all chips at once against single runs (1e-8 dB); a '
                    'circuit without temperatures gives the same numbers and file as before; round trip and renaming. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_temperature_variation', 'selftests_temperature'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_circuit_temperature_network_file',
        label='Photonic circuits: thermal resistances from the file of a heat model',
        description='CPU checks of photonic_circuit.temperature.check_network (no model run): an interferometer with '
                    'two heaters whose resistances come from an exported network (resistances, RC network; heater and '
                    'core as different pins) against the same numbers typed in: spectrum, temperatures and tuned '
                    'powers (1e-8), renaming and removing a part, contradicting and missing data. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_temperature_network_file', 'selftests_temperature'),
        max_wall_time=20.0),
    SelfTestCase(
        name='photonic_circuit_self_heating',
        label='Photonic circuits: ring warmed by its light',
        description='CPU checks of photonic_circuit.self_heating (no model run): number and stability of the states of '
                    'a ring on both sides of the edges of its bistable range and of the least power that has one, '
                    'against p = a / (1 + (d - p)^2) (3e-3 half linewidths); the heat of a modulated ring against the '
                    'light it loses (1e-6), cold and hot start; refusals. error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_self_heating', 'selftests_temperature'),
        max_wall_time=30.0),
    SelfTestCase(
        name='photonic_circuit_feedback_laser',
        label='Photonic circuits: laser that reacts to light, by itself',
        description='CPU checks of photonic_circuit.laser_dynamics and feedback (no model run): without an echo the '
                    'steady laser of any link (1e-9); relaxation oscillation after a weak echo (1 %); compression, '
                    'damping and emission against laser.LumpedLaser.small_signal; phase and power noise against the '
                    'linear equations. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_feedback_laser', 'selftests_feedback'),
        max_wall_time=60.0),
    SelfTestCase(
        name='photonic_circuit_feedback_echo',
        label='Photonic circuits: laser frequency and power behind an echo',
        description='CPU checks of photonic_circuit.feedback (no model run): frequency shift (1e-3 of the largest) and '
                    'power (2e-5) against the steady Lang-Kobayashi equation for a long, a short and no delay; two '
                    'echoes equal to one; strength C, delay, level and phase of the estimate. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_feedback_echo', 'selftests_feedback'),
        max_wall_time=90.0),
    SelfTestCase(
        name='photonic_circuit_feedback_instability',
        label='Photonic circuits: laser made unstable by an echo',
        description='CPU checks of photonic_circuit.feedback (no model run): a laser damped 3 dB below the safe level '
                    'and undamped above it at the worst phase and delay, with the warning; number, places and kind of '
                    'the states of a strong echo by direct search. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_feedback_instability', 'selftests_feedback'),
        max_wall_time=60.0),
    SelfTestCase(
        name='photonic_circuit_feedback_modulated',
        label='Photonic circuits: echo through driven modulators',
        description='CPU check of photonic_circuit.feedback (no model run): the wave that acts on a laser behind a '
                    'driven phase modulator and ring modulator, step by step in time, against the periodic link solver '
                    '(3 % rms). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_feedback_modulated', 'selftests_feedback'),
        max_wall_time=60.0),
    SelfTestCase(
        name='photonic_circuit_feedback_use',
        label='Photonic circuits: reacting laser in files, random chips, refusals',
        description='CPU checks of photonic_circuit (no model run): file round trip and result dicts, a circuit '
                    'without the option gets no new entries, power and relaxation frequency at a temperature, random '
                    'chips against single runs, refusals with their places. error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_photonic_circuit_check('check_circuit_feedback_use', 'selftests_feedback'),
        max_wall_time=60.0),
    SelfTestCase(
        name='web_circuit_edits',
        label='GUI: photonic circuit view, edits and files',
        description='Requests of web.circuit_api without a browser (no model run): examples, placing, connecting, a '
                    'refusal, undo, renaming, a problem at its field, relative file names on Save. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_web_check('check_circuit_view_edits'),
        max_wall_time=20.0),
    SelfTestCase(
        name='web_circuit_results',
        label='GUI: photonic circuit view, runs and results',
        description='Requests of web.circuit_api without a browser (no model run): a ring spectrum and a fibre link '
                    'run, thinned curves keep their extremes, numbers and every plot, outdated results, saved files, '
                    'the page of the link. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_web_check('check_circuit_view_results'),
        max_wall_time=30.0),
    SelfTestCase(
        name='circuit_lle_steady',
        label='Kerr frequency combs: Lugiato-Lefever homogeneous states, instability and soliton steady states',
        description='CPU checks of circuit.lugiato_lefever (no model run): homogeneous roots of rho (1 + (zeta - '
                    'rho)^2) = f^2 (f^2 = 3, both Kerr signs; cubic 1e-9, stationary 1e-12); modulational '
                    'instability closed forms (threshold f^2 = 1 and line 8 at zeta = 1 for d2 = 1/32, line 6 at '
                    'zeta = 1.5; 1e-12), the Jacobian stable / unstable at f^2 = 1 -+ 1e-4 and its whole spectrum '
                    '-1 +- sqrt(rho^2 - k_mu^2) at rho = 1.5 (1e-9); the Newton soliton at zeta = 20, f = 4.5, d2 = 0.4 '
                    '(256 lines): stable, at rest, photon balance sum |psi_mu|^2 = f Re psi_0 (1e-9), peak 2 zeta, '
                    'FWHM 1.763 sqrt(d2 / (2 zeta)) and tail decay pi w of the sech approximation (15 %), the '
                    'branch end of the detuning continuation at pi^2 f^2 / 8 (10 %); a 1 THz silicon nitride ring: '
                    'Kerr conversions (n2, gamma, photon g; 1e-12), D_int from resonances, homogeneous states vs '
                    'KerrResonator travelling (energy, amplitude, through power; with a thermal shift G = K / 2 vs K '
                    '+ G; 1e-9), a physical soliton with P = through + drop + kappa_i E (1e-9); refusals. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_circuit_lle_check('check_circuit_lle_steady'),
        max_wall_time=30.0),
    SelfTestCase(
        name='circuit_lle_dynamics',
        label='Kerr frequency combs: Lugiato-Lefever time integration, sweeps, thermal and Raman shifts',
        description='CPU checks of circuit.lugiato_lefever (no model run): the ERK4(3) interaction-picture '
                    'integrator settling on the homogeneous state from zero (a batch of two detunings, both Kerr '
                    'signs, the physical ring vs KerrResonator; 1e-8), sideband growth at rho = 1.5, zeta = 1 between '
                    'tau = 10 and 30 at -1 + sqrt(rho^2 - k_mu^2) (1e-3) with line 11 fastest, the photon number with '
                    'Raman and self-steepening and the Hamiltonian of the lossless unpumped equation (1e-8 over tau = '
                    '2), fourth order of fixed steps (3.3-4.7) and adaptive steps (1e-6), a linear detuning sweep '
                    '(trace 1e-12, quasi-static energy 3 %), thermal equilibrium with G = K / 2 after 24 thermal '
                    'times (1e-6), the Newton soliton as a fixed point (1e-6 over tau = 5), and silica Raman at a '
                    '200 GHz FSR shifting it to negative lines by 0.5-2 x the first-moment estimate t_R mean((d|psi|^2'
                    '/dtheta)^2) / 2 after tau = 12, polished by Newton in a moving frame (1e-4). error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_circuit_lle_check('check_circuit_lle_dynamics'),
        max_wall_time=30.0),
    SelfTestCase(
        name='sparameter_format',
        label='S-parameters: shared result format, Touchstone round trips, port-sweep assembly',
        description='CPU checks of core.sparameters (no model run) on a random 3-port over 7 frequencies: result '
                    'entries read back exactly; Touchstone 1.0 / 2.0 in RI / MA / DB parsed back to 1e-11 (13 '
                    'significant digits) with port names, modes, planes, normalisation and phase reference from the '
                    'comment lines, a .s3p file and a power-wave 2-port at 50 / 75 ohm likewise; three single-column '
                    'runs merged into the full matrix exactly (an incomplete merge gets an export note and no file; a '
                    'column measured twice and other frequencies refused); a mode-monitor column from fractions and '
                    'phases on descending frequencies with one NaN frequency dropped (1e-12); power normalisation '
                    '|S_ij|^2 p_i / p_j (1e-12); unitarity, passivity and reciprocity measures of known matrices '
                    '(1e-12). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_circuit_check('check_sparameter_format', 'selftests_sparameter_network'),
        max_wall_time=10.0),
    SelfTestCase(
        name='circuit_sparameter_network',
        label='Photonic circuits: cascaded Touchstone guides, Mach-Zehnder, rings, Fabry-Perot',
        description='CPU checks of circuit.sparameter_network (no model run), guides n_eff 2.4, n_g 4.2 at 1550 nm, 2 '
                    'dB/cm: two guides (100, 250 um) written to Touchstone files, read back and cascaded equal one '
                    'guide of 350 um on the table grid (1e-11) and between table points (polar interpolation, 1e-10), '
                    'extrapolation refused; a Mach-Zehnder of two ideal 3 dB couplers, 100 / 110 um arms and a pi/3 '
                    'shifter against 0.5 (e1 - e2), -0.5j (e1 + e2) and sin^2 of half the phase difference (1e-10), '
                    'unitary and reciprocal; an all-pass ring (10 um radius, coupling 0.05) against (t - a e^-j phi) '
                    '/ (1 - t a e^-j phi) over +-12 nm (1e-10), |S21|^2 at the resonances predicted from n_g equal '
                    'to ((t - a) / (1 - t a))^2 and half an FSR away ((t + a) / (1 + t a))^2 (1e-9), minima there; '
                    'an add-drop ring (couplings 0.05 / 0.08) against its through and drop closed forms (1e-10), '
                    'unitary when lossless; a Fabry-Perot (R 0.7 / 0.5, 50 um lossy guide) against the Airy formula '
                    '(1e-10), unitary when lossless; a nested lossy network (Y-splitter, the Mach-Zehnder as a '
                    'sub-circuit, the ring, a lossy reflector before a mirror) passive and reciprocal (1e-12); '
                    'refusals (loose port, port used twice, mixed normalisations, incomplete tables, an undamped '
                    'lossless loop on resonance, bad values). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_circuit_check('check_sparameter_circuits', 'selftests_sparameter_network'),
        max_wall_time=10.0),
    SelfTestCase(
        name='superconducting_film',
        label='Superconducting films: conductivity, sheet inductance, quasiparticle response',
        description='CPU checks of core.superconducting_film (no model run): sigma_2 of the Mattis-Bardeen integrals at '
                    'h f = 0.001 Delta against pi Delta tanh(Delta / 2kT) / (hbar omega) at T = 0 and 0.6 T_c (1e-3) '
                    'and the thin dirty film L = hbar R_s / (pi Delta tanh(Delta / 2kT)); sigma_1 and the change of '
                    'sigma_2 of a thermal quasiparticle density at kT = 0.07 Delta against the integrals (5 %, first '
                    'order in kT / Delta); bulk and two-face films, the kinetic and magnetic parts of the sheet '
                    'inductance against the energy integrals of the cosh current profile, d ln L / d ln lambda by '
                    'differences. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_superconducting_film,
        max_wall_time=10.0),
    SelfTestCase(
        name='spectral_gap_model',
        label='Band gap model: gap, soft gradient at crossings, best step',
        description='CPU checks of core.spectral_gap (no model run): two bands c -+ |v_k + z| at two Bloch vectors '
                    'against the closed-form gap (1e-6) and its optimum in a ball, with a bound, a fixed mean and both '
                    '(3e-5, single precision derivatives); the soft gradient of random Hermitian and real matrices at '
                    'two equal bands against central differences (2e-5), also after a correction and a moved origin; '
                    'packed input; the projection on ball, box and plane by its variational inequality; the trust '
                    'region rule. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_spectral_gap,
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_device_jacobians',
        label='Electrical circuits: device Jacobians and Newton limiting',
        description='CPU checks of core.circuit_devices (no model run): conductance and capacitance of a diode '
                    '(forward beyond FC VJ, small forward, reverse, breakdown), n / p MOSFETs (level 1 with body '
                    'effect, overlap / bulk capacitances and body diode: cutoff, linear, saturation and the two '
                    'drain-source swapped regions) and npn / pnp BJTs (forward, reverse, saturation; VAF, IKF, TF, TR) '
                    'against central differences of current and charge (h = 1 uV, entrywise 1e-5 of |J_ij| + 1e-4 '
                    'max |J|), currents and Jacobian rows / columns summing to zero (1e-9); pnjlim\'s logarithmic '
                    'step and a small step left untouched; the limiting round trip of diode (also the reflected '
                    'breakdown limiting), nmos and npn: limited, equal to the evaluation at the limited junctions '
                    'linearised back (1e-10), different from the unlimited value, bit-identical to it at convergence. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_device_jacobians'),
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_netlist',
        label='Electrical circuits: .subckt flattening, .param substitution, .model refusals',
        description='CPU checks of core.circuit_netlist (no model run): two instances of a diode .subckt (a '
                    'parameter override, a default, a global .param inside) flatten to X1.R1 ... with internal nodes '
                    'X1.mid and the operating point of the hand-written flat netlist (1e-9); .param numbers, chains '
                    'and {name} / bare names inside PULSE / PWM; refusals of unknown / out-of-bounds model '
                    'parameters, an unknown model type, a missing / wrong-device / duplicate model, .model inside a '
                    '.subckt, an unknown parameter, an undeclared override, a pin-count mismatch, an unknown card and '
                    'three coupled inductors with K = 0.9, 0.9, -0.9 (eigenvalue -0.8: not passive; with model_check '
                    "'warning' the netlist and one report; three times 0.9 or 1 is accepted)."
                    ' error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_netlist'),
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_export_round_trip',
        label='Electrical circuits: lumped .subckt export read back by an AC sweep',
        description='CPU checks of core.circuit_export.lumped_subckt through parse_netlist and ac_sweep (no model '
                    'run): a 2-winding \'pair\' (R with mutual resistance -> H on 0 V sense sources, L -> L + K) '
                    'driven by 1 A AC per port gives Z = R + j omega L, a 3-terminal \'node\' Maxwell C and G '
                    '(branch C / R) driven by 1 V per terminal gives Y = G + j omega C, at 50 Hz and 5 kHz (1e-9: '
                    '%.12g numbers). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_export'),
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_foster_network_export',
        label='Electrical circuits: RC (Foster) and resistance networks read back by an AC sweep',
        description='CPU checks of core.foster_network.FosterNetwork.subckt and of the open-circuit resistance matrix '
                    'of core.circuit_export.lumped_subckt (no model run): one port (chain of parallel R and C) and '
                    'three ports (one RC node per time constant, mutual terms of both signs), 1 A AC into one port at '
                    'a time, against Z_ij = sum_k g_ik g_jk / (1 + j omega tau_k) from 0 to 100 kHz (1e-9: %.12g '
                    'numbers). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_foster_network'),
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_coupled_lines_export',
        label='Electrical circuits: coupled transmission lines, S parameters and the ladder subcircuit',
        description='CPU checks of core.transmission_lines.CoupledLines (no model run): two unlike lossy coupled lines '
                    'half a wavelength long; the impedances of their S parameters against the matrix exponential of '
                    'the line equations (1e-9; 1e-6 where the line is nearly open), the modes against the eigenvalue '
                    'equation, and an AC sweep of the R, L, C, G ladder against the exact scattering (second order in '
                    'the cell). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_coupled_lines'),
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_source_breakpoints',
        label='Electrical circuits: PULSE / PWM values, period means, breakpoints and their landing',
        description='CPU checks of core.circuit_sources and circuit_transient (no model run): PULSE values on every '
                    'segment and the corners of two cycles; the carrier-period mean of PWM = vlo + d (vhi - vlo) with '
                    'finite edges for a fixed duty and for sinusoidally sampled duties (exact trapezoid over the '
                    'corners, 1e-12); ideal PWM edges as one left-continuous corner each; simulate_transient of an '
                    'ideal-edge PULSE and a PWM into RC loads recording a step time on every corner (1e-12 of '
                    't_end) and the jump one step after its corner. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_sources'),
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_linear_transients',
        label='Electrical circuits: RC / RL steps and the order of the time schemes',
        description='CPU checks of core.circuit_transient.simulate_transient (no model run): an RC step (tau = 1 ms) '
                    'with fixed steps tau / 10 and tau / 20 over 2 tau: the final error falls 1.6-2.4x for backward '
                    'Euler and 3-5x for BDF2 and TR-BDF2; adaptive BDF2 (tolerance 1e-4) RC and RL steps within 2e-3 '
                    'of 1 - exp(-t / tau) and tau read from the 1 - 1/e crossing (5e-3). '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_linear_transients'),
        max_wall_time=20.0),
    SelfTestCase(
        name='mna_nonlinear_dc',
        label='Electrical circuits: diode Lambert W, MOSFET square law, BJT forward activity',
        description='CPU checks of core.circuit_transient.operating_point (no model run): diode + R against the '
                    'Lambert-W solution I = n VT W(x) / R - IS (Halley iterations; 1e-4), an nmos (bulk at the '
                    'source, GAMMA 0) in saturation beta / 2 (VGS - VT)^2 (1 + lambda VDS) at three biases, in the '
                    'linear region and cut off, a pmos in saturation, and an npn with IC = IS exp(VBE / VT) (1 + VCB / '
                    'VAF) (Gummel-Poon\'s Early factor: VCB, not VCE) and IB = IC0 / BF at three biases (1e-6 + '
                    'gmin 1e-11 A). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_nonlinear_dc'),
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_jfet',
        label='Electrical circuits: level-1 JFET (regions, swapped drain and source, bias point, small signal)',
        description='CPU checks of core.circuit_devices.jfet and circuit_transient (no model run): conductance and '
                    'capacitance of an njf and a pjf (LAMBDA, gate junctions with CGS / CGD) cut off, in the linear '
                    'and saturation regions, with a forward gate and with drain and source swapped against central '
                    'differences, currents and Jacobian rows / columns summing to zero; the limiting round trip; '
                    'operating points against BETA (VGS - VTO)^2 (1 + LAMBDA VDS), BETA VDS (2 (VGS - VTO) - VDS) (1 + '
                    'LAMBDA VDS) and 0 for both polarities, also at VDS < 0 (1e-6 + gmin 1e-11 A); a self-biased '
                    'stage with RD and RS (I = 1 mA in closed form, the internal nodes) and its small-signal gain '
                    '-gm RL / (1 + gm RS) (1e-5). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_jfet'),
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_transmission_line',
        label='Electrical circuits: ideal transmission line (bounce diagram, delay, input impedance, dc)',
        description='CPU checks of core.circuit_lines (T elements) on circuit_mna and circuit_transient (no model run, '
                    '< 1000 steps of <= 7 unknowns): both ends of a mismatched 50 ohm, 1 ns line (25 ohm source, 100 '
                    'ohm load) after a 1 V step against the bounce diagram at every step end over 7.5 delays, fixed '
                    'and adaptive steps (1e-9), no step above a quarter delay; a delayed sine within the linear '
                    'reading error 1.1 (omega h)^2 / 8 without restarts from smooth waves; a capacitor load charging '
                    'with Z0 C (2e-3); the dc through connection; the input impedance with a 100 ohm load and a '
                    'short at omega TD = 0 .. pi, the half wave (tan = 0) included, against Z0 (ZL + j Z0 tan) / (Z0 '
                    '+ j ZL tan) (1e-9); a step longer than the delay refused, snapshot / restore bitwise, step caps '
                    'and syntax refusals. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_transmission_line'),
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_switching_transients',
        label='Electrical circuits: half-wave rectifier and ideal-switch buck converter',
        description='CPU checks of core.circuit_transient.simulate_transient (no model run, a few thousand steps): '
                    'a 10 V / 1 kHz half-wave rectifier with 10 uF || 1 kohm over 5 periods (last-period peak Vp - '
                    '0.5..1.0 V, ripple within 30 % of I / (f C)); a 12 V buck converter (time-controlled PWM switch '
                    'RON 10 mohm at D = 0.5 and 100 kHz, freewheeling diode, 100 uH, 10 uF, 2 ohm) started from IC= '
                    'near its averaged steady state, over 20 periods: mean output over the last 5 periods within 2 % '
                    'of D Vin - (1 - D) Vd - D RON I (Vd of the diode at the load current), mean inductor current '
                    'within 2 % of Vout / R, inductor ripple within 10 % of (Vin - RON I - Vout) D T / L. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_switching_transients'),
        max_wall_time=60.0),
    SelfTestCase(
        name='mna_switch_ideal_edge',
        label='Electrical circuits: voltage-controlled switch on an ideal-edge gate',
        description='CPU checks of core.circuit_transient.simulate_transient (no model run, ~100 steps): a '
                    'voltage-controlled switch (RON 1 ohm, ROFF 1 Gohm, VT 0.5 V, VH 0.1 V) whose control is an '
                    'ideal-edge PULSE gate (0 -> 2 V at 1 ms, back at 3 ms) halved by a resistive divider, charging '
                    '1 uF through RON + 999 ohm from 1 V (adaptive BDF2, tolerance 1e-4): the run completes (the '
                    'control right after each edge, CircuitSystem start probe, reports a start event instead of '
                    'endless retakes), the switch flips on the step that starts at each edge (the step before ends '
                    'on it within 1e-12 of t_end; two start events, no inside event) and v(out) follows the '
                    'piecewise RC charging (tau 1 ms on, ROFF leakage off) within 2e-3 V. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_switch_ideal_edge'),
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_field_port',
        label='Electrical circuits: FieldCircuit with a one-port fake field',
        description='CPU checks of core.circuit.FieldCircuit (no model run) with a one-unknown field x = R (rhs + '
                    'I) seen as V = Z I + V0 (Z = 50 ohm, V0 = 0.2 V) in an R C L circuit: the stationary port current '
                    '(1 - V0) / (R1 + Z); 20 default backward-Euler steps and 20 BDF2 steps through '
                    'stage_coefficients equal to the same circuit with a resistor and a 0.2 V source in place of the '
                    'port (1e-9), the returned field solution equal to the port voltage, the port current to the '
                    'resistor current, one history row per step and the column response solved once; series '
                    '(the circuit_probe samples) of I(X1), V(a, b) and V(a) equal to the history rows, refusals of '
                    'bad names. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_field_port'),
        max_wall_time=10.0),
    SelfTestCase(
        name='mna_step_end_edges',
        label='Electrical circuits: ideal edges on the step ends of the sub-step loop',
        description='CPU checks of core.circuit_mna.CircuitSystem.breakpoints and core.sub_steps.SubStepLoop (no model '
                    'run, ~200 steps): a PWM source, a time-controlled switch and one with 10 us ramps (crossing 0.5 '
                    'mid-ramp), 2 edges per period at T / 4 and 3 T / 4: 192 windows of T / 12 meeting at accumulated '
                    'times hold each edge exactly once; fixed BDF2 steps of T / 12 of an R-L (1 mH, 10 ohm fake field '
                    'port) over 4 periods restart at each of the 8 edges and stay within 1.5 % of the piecewise '
                    'exponential current, for the switch (1 mohm / 10 ohm) and for the 0 / 1 V source with the step '
                    'ends on the edges and 1e-10 (relative) past and before them. Distinct c0 / dt (operator '
                    'factorisations): 2 (backward Euler 1 / h, BDF2 1.5 / h); 5 with the ends past the edges, whose '
                    'first step exceeds max_step = h and is split in halves (2 / h, 3 / h, then (5 / 3) / h). '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_core_circuit_check('check_circuit_step_end_edges'),
        max_wall_time=10.0),
)
