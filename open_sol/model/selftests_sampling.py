"""Self-tests of the parameter study (StudySpec.parameter_study): CPU checks of its parts without a model run (samples,
distributions, statistics, yield interval, sensitivity, parameter sets and refusals, report, text tables) and a 1D heat
slab whose rise is known in closed form, sampled and at a corner."""
import math

import numpy as np

from .schema import STATIONARY_STUDY, SelfTestCase
from .selftest_helpers import SubChecks
from .spec import (CornerSpec, DerivedValueSpec, DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec,
                   ParameterSpec, ParameterStudySpec, PhysicsSpec, ResultLimitSpec, SolverDefaultsSpec, StudySpec,
                   SweepSpec, VariedParameterSpec)

_LENGTH = 1e-3        # m, the 1D slab: x_lo insulated, x_hi held
_CELLS = 10
_CONDUCTIVITY, _SOURCE = 2.0, 5e7   # nominal W/(m K), W/m^3
_SAMPLES, _SEED = 12, 7
# the cell-centred chain gives the rise Q L^2 / (2 k) exactly, float32 T to ~1e-6 of it (uncalibrated)
_RISE_TOLERANCE = 1e-4
_EXACT = 1e-9         # closed forms in float64 with a generous margin
_MONTE_CARLO, _CORNERS = 'monte carlo', 'corners'


def _rise(source, conductivity):
    """Max temperature rise [K] of the slab."""
    return source * _LENGTH ** 2 / (2.0 * conductivity)


def _slab_spec(parameter_study=None):
    """Stationary 1D heat slab (cpu) with k = k_fit, Q = Q_heat and the derived value rise_max."""
    return ModelSpec(
        title='Self-test: parameter study of a 1D heat slab',
        parameters=[ParameterSpec('k_fit', repr(_CONDUCTIVITY)), ParameterSpec('Q_heat', repr(_SOURCE))],
        domain=DomainSpec(size_x=_LENGTH, size_y=None),
        materials=[MaterialSpec('solid', properties={'k': 'k_fit'}, selection=['all'])],
        physics=[PhysicsSpec('heat', 'heat', settings={'geometry': 'planar', 'T0': 300.0}, features=[
            FeatureSpec('source', 'heat_source', ['all'], {'Q': 'Q_heat'}),
            FeatureSpec('sink', 'temperature', ['x_hi'], {'temperature': 300.0})])],
        mesh=MeshSpec(mode='uniform', dx=_LENGTH / _CELLS),
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY, parameter_study=parameter_study),
        derived_values=[DerivedValueSpec('rise_max', 'T_rise', [], 'max')])


def _tolerances():
    """k_fit normal 5 %, Q_heat uniform +-10 %."""
    return [VariedParameterSpec('k_fit', 'normal', 0.05, relative=True),
            VariedParameterSpec('Q_heat', 'uniform', '0.1*Q_heat')]


def _run_specs():
    """The slab sampled (correlated, one limit at the nominal rise) and at the corner k -2 sigma, Q +2 sigma."""
    return {
        _MONTE_CARLO: _slab_spec(ParameterStudySpec(
            _tolerances(), 'monte_carlo', samples=_SAMPLES, seed=_SEED, correlations=[['k_fit', 'Q_heat', 0.5]],
            limits=[ResultLimitSpec('rise_max', upper=repr(_rise(_SOURCE, _CONDUCTIVITY)))])),
        _CORNERS: _slab_spec(ParameterStudySpec(
            _tolerances(), 'corners', corners=[CornerSpec('hot', {'k_fit': '-2 sigma', 'Q_heat': '2 sigma'})]))}


def _check_runs(results_by_name):
    """Every run's rise against the closed form at its stored parameters, then the statistics, the yield, the corner's
    own parameters and the run left live."""
    checks = SubChecks()
    for name, results in results_by_name.items():
        report = results.parameter_study()
        table = report['table']
        rise = np.asarray(table['derived']['rise_max'])
        exact = _rise(np.asarray(table['parameters']['Q_heat']), np.asarray(table['parameters']['k_fit']))
        checks.add_error(f'{name}: rise of every run', float(np.max(np.abs(rise / exact - 1.0))), _RISE_TOLERANCE)
        checks.add(f'{name}: runs', table['kind'][0] == 'nominal' and set(table['status']) == {'completed'}
                   and report['counts']['runs'] == len(rise) - 1 and not report['partial'], report['message'])
        checks.add_relative(f'{name}: live run', results.summary()['derived']['rise_max'], rise[-1], _EXACT)
        hottest = [float(np.max(results.run_field(label, 'T').values)) - 300.0 for label in table['label']]
        checks.add_error(f'{name}: kept field of every run', float(np.max(np.abs(np.array(hottest) / exact - 1.0))),
                         _RISE_TOLERANCE + 1e-6 * 300.0 / float(np.min(exact)))   # float32 T
        if name == _MONTE_CARLO:
            statistics = report['statistics']['rise_max']
            checks.add_relative('mean', statistics['mean'], float(np.mean(exact[1:])), _RISE_TOLERANCE)
            checks.add_relative('std', statistics['std'], float(np.std(exact[1:], ddof=1)), 100.0 * _RISE_TOLERANCE)
            passed = int(np.count_nonzero(exact[1:] <= _rise(_SOURCE, _CONDUCTIVITY)))
            checks.add('yield', len(exact) == _SAMPLES + 1 and report['yield']['all']['passed'] == passed
                       and 0 < passed < _SAMPLES, report['yield'])
        else:
            spread = 0.1 * _SOURCE * math.erf(math.sqrt(2.0))   # the uniform quantile at 2 sigma
            hot = _rise(_SOURCE + spread, 0.9 * _CONDUCTIVITY)
            checks.add_relative('corner', rise[table['label'].index('hot')], hot, _RISE_TOLERANCE)
    return checks.result()


def _check_samples(_results):
    """Moments and correlation of a seeded sample within 4 standard errors, stratification of the Latin hypercube, the
    distributions against their closed forms."""
    from .kept_fields import KEPT_RUNS, kept_run_indices
    from .sampling import Marginal, correlation_factor, correlation_matrix, normal_cdf, normal_scores
    checks = SubChecks()
    names, n = ('a', 'b'), 4000
    matrix = correlation_matrix(names, [('a', 'b', 0.6)])
    scores = normal_scores('monte_carlo', n, matrix, 3)
    checks.add_error('mean', float(np.max(np.abs(scores.mean(axis=0)))), 4.0 / math.sqrt(n))
    checks.add_error('std', float(np.max(np.abs(scores.std(axis=0) - 1.0))), 4.0 / math.sqrt(2.0 * n))
    checks.add_error('correlation', abs(float(np.corrcoef(scores.T)[0, 1]) - 0.6), 4.0 * 0.64 / math.sqrt(n))
    checks.add('repeatable', np.array_equal(scores, normal_scores('monte_carlo', n, matrix, 3)))
    checks.add('extended', np.allclose(scores[:10], normal_scores('monte_carlo', 10, matrix, 3), rtol=1e-12))
    n = 200
    for label, target in (('independent', np.eye(2)), ('correlated', matrix)):
        scores = normal_scores('latin_hypercube', n, target, 5)
        strata = np.sort(np.floor(normal_cdf(scores) * n).astype(int), axis=0)
        checks.add(f'{label} strata', np.array_equal(strata, np.tile(np.arange(n)[:, None], (1, 2))))
    # reordered ranks: the correlation of the values misses the target by the non-linearity of the scores only
    checks.add_error('hypercube correlation', abs(float(np.corrcoef(scores.T)[0, 1]) - 0.6), 0.05)
    many = kept_run_indices(1000)
    checks.add('runs whose fields are kept', kept_run_indices(5) == [0, 1, 2, 3, 4] and len(many) == KEPT_RUNS
               and many[0] == 0 and many[-1] == 999 and max(np.diff(many)) - min(np.diff(many)) <= 1, many)
    full = np.ones((3, 3))
    checks.add('semidefinite factor', np.allclose(correlation_factor(full) @ correlation_factor(full).T, full))

    lognormal = Marginal('lognormal', 2.0, 0.5)
    u = math.exp(math.log(float(lognormal.values(1.0)) / 2.0) ** 2)   # exp(sigma_log^2)
    checks.add_relative('lognormal median', lognormal.values(0.0), 2.0, _EXACT)
    checks.add_relative('lognormal std', 2.0 * math.sqrt(u * (u - 1.0)), 0.5, _EXACT)
    half = Marginal('truncated_normal', 1.0, 0.2, lower=1.0)   # the half normal: its median is the 75 % quantile
    checks.add_relative('half normal median', half.values(0.0), 1.0 + 0.2 * 0.6744897501960817, _EXACT)
    checks.add_relative('half normal kept', half.kept_probability(), 0.5, _EXACT)
    both = Marginal('truncated_normal', 1.0, 0.2, 0.8, 1.2).values(np.array([-8.0, 0.0, 8.0]))
    checks.add('truncated ends', np.allclose(both, [0.8, 1.0, 1.2], rtol=1e-6) and both[0] >= 0.8 and both[2] <= 1.2)
    checks.add('uniform', np.allclose(Marginal('uniform', 1.0, 0.2).values(np.array([-8.0, 0.0, 8.0])),
                                      [0.8, 1.0, 1.2], rtol=1e-12))
    checks.add_relative('sign change normal', Marginal('normal', 1.0, 0.5).sign_change_probability(),
                        0.5 * math.erfc(math.sqrt(2.0)), _EXACT)
    checks.add_relative('sign change uniform', Marginal('uniform', -1.0, 2.0).sign_change_probability(), 0.25, _EXACT)
    return checks.result()


def _check_statistics(_results):
    """Summary statistics, the Wilson interval, the regression of an exact plane, the report of a table with a failed
    and a not converged run, and the missed limit and lines of a grid."""
    from .parameter_study import grid_plots, missed_limits_text, resolve_parameter_study, study_report
    from .sampling import linear_sensitivity, summary_statistics, wilson_interval
    checks = SubChecks()
    record = summary_statistics([5.0, 1.0, 3.0, 2.0, 4.0])
    for key, value in (('mean', 3.0), ('std', math.sqrt(2.5)), ('standard_error', math.sqrt(0.5)), ('min', 1.0),
                       ('max', 5.0)):
        checks.add_relative(key, record[key], value, _EXACT)
    checks.add('percentiles', np.allclose([record['percentiles'][key] for key in ('5', '50', '95')], [1.2, 3.0, 4.8]))
    z = 1.959963984540054   # both ends solve (p - 0.8)^2 = z^2 p (1 - p) / 10
    checks.add_error('wilson', max(abs((p - 0.8) ** 2 - z * z * p * (1.0 - p) / 10.0)
                                   for p in wilson_interval(8, 10)), _EXACT)
    checks.add('wilson ends', np.allclose([*wilson_interval(0, 10), *wilson_interval(10, 10)],
                                          [0.0, z * z / (10.0 + z * z), 10.0 / (10.0 + z * z), 1.0], rtol=1e-9))
    samples = np.random.default_rng(1).standard_normal((8, 2)) * [1.0, 0.1]
    fit = linear_sensitivity(samples, 3.0 + 2.0 * samples[:, 0] - 5.0 * samples[:, 1], ['a', 'b'])
    checks.add_relative('slope a', fit['coefficients']['a']['slope'], 2.0, _EXACT)
    checks.add_relative('slope b', fit['coefficients']['b']['slope'], -5.0, _EXACT)
    checks.add_relative('r squared', fit['r_squared'], 1.0, _EXACT)
    checks.add('undetermined', linear_sensitivity(samples[:3], samples[:3, 0], ['a', 'b'])['coefficients'] is None)

    spec = _slab_spec(ParameterStudySpec(_tolerances(), samples=4, limits=[ResultLimitSpec('rise_max', 1.0, 3.0)]))
    resolved = resolve_parameter_study(spec, {'k_fit': _CONDUCTIVITY, 'Q_heat': _SOURCE})[0]
    table = {'kind': resolved.kinds, 'status': ['completed', 'completed', 'failed', 'not_converged', 'completed'],
             'parameters': {name: resolved.values[:, index] for index, name in enumerate(resolved.names)},
             'derived': {'rise_max': [2.0, 2.0, math.nan, 2.0, 4.0]}}   # nominal first; 2 of the 4 runs are usable
    report = study_report(resolved, table, False)
    yields = report['yield']['all']
    checks.add('failed runs', yields['passed'] == 1 and yields['fraction'] == 0.25
               and yields['computed']['fraction'] == 0.5 and report['statistics']['rise_max']['n'] == 2
               and report['statistics']['rise_max']['left_out'] == 2
               and table['within_limits'] == [True, True, None, None, False], report)

    values = [VariedParameterSpec('k_fit', values=[1.0, 2.0]), VariedParameterSpec('Q_heat', values=[1e7, 2e7])]
    spec = _slab_spec(ParameterStudySpec(values, 'grid', limits=[ResultLimitSpec('rise_max', upper=6.0)]))
    resolved = resolve_parameter_study(spec, {'k_fit': _CONDUCTIVITY, 'Q_heat': _SOURCE})[0]
    table = {'label': resolved.labels, 'kind': resolved.kinds, 'status': ['completed'] * 4,
             'parameters': {name: resolved.values[:, index] for index, name in enumerate(resolved.names)},
             'derived': {'rise_max': [5.0, 10.0, 2.5, 5.0]}}   # k outer, Q inner: the second run is over 6
    report = {'method': 'grid', 'seed': None, 'names': resolved.names, 'table': table,
              **study_report(resolved, table, False)}
    text = missed_limits_text(report)
    checks.add('missed limit named', text.startswith('1 of 4 runs misses a limit') and 'Q_heat = 2e+07' in text
               and 'rise_max = 10' in text, text)
    checks.add('random samples: no such text', missed_limits_text({**report, 'seed': 1}) == '')
    plots = {parameter: xy for _name, parameter, xy in grid_plots(report)}
    checks.add('a line per other value', list(plots) == ['k_fit', 'Q_heat'] and np.array_equal(
        plots['Q_heat']['series']['k_fit = 1'], [5.0, 10.0]) and np.array_equal(
        plots['k_fit']['series']['Q_heat = 2e+07'], [10.0, 5.0]), {name: list(xy['series']) for name, xy in plots.items()})
    return checks.result()


def _check_sets(_results):
    """Corner, grid and list runs, the refusals and warnings, JSON round trip, renames, the GUI's text tables."""
    from ..app_state.parameter_study import shown_tables
    from .parameter_study import resolve_parameter_study
    from .schema import get_registry
    checks = SubChecks()

    def resolved(study, change=None):
        spec = _slab_spec(study)
        spec.parameters.append(ParameterSpec('k_twice', '2*k_fit'))
        if change is not None:
            change(spec)
        return resolve_parameter_study(spec, {'k_fit': _CONDUCTIVITY, 'Q_heat': _SOURCE, 'k_twice': 4.0})
    corners = resolved(ParameterStudySpec([VariedParameterSpec('k_fit', spread=0.1),
                                           VariedParameterSpec('Q_heat', spread=1e6)], 'corners', corner_sigma=3.0))[0]
    checks.add('all corners', corners is not None and corners.labels == [
        'nominal', 'k_fit- Q_heat-', 'k_fit- Q_heat+', 'k_fit+ Q_heat-', 'k_fit+ Q_heat+'] and np.allclose(
            corners.values[1:], [[1.7, 4.7e7], [1.7, 5.3e7], [2.3, 4.7e7], [2.3, 5.3e7]]))
    lists = [VariedParameterSpec('k_fit', values=[1.0, 'k_fit']), VariedParameterSpec('Q_heat', values=[1e7, 2e7])]
    grid, rows = resolved(ParameterStudySpec(lists, 'grid'))[0], resolved(ParameterStudySpec(lists, 'list'))[0]
    checks.add('grid', grid is not None and grid.values.tolist() == [[1.0, 1e7], [1.0, 2e7], [2.0, 1e7], [2.0, 2e7]])
    checks.add('list', rows is not None and rows.values.tolist() == [[1.0, 1e7], [2.0, 2e7]])
    checks.add('run count', ParameterStudySpec(lists, 'grid').run_count() == 4
               and ParameterStudySpec(lists, samples=9).run_count() == 10)

    names = ('k_fit', 'Q_heat', 'k_twice')
    three = [VariedParameterSpec(name, spread=0.01, relative=True) for name in names]
    contradicting = [['k_fit', 'Q_heat', 0.9], ['k_fit', 'k_twice', 0.9], ['Q_heat', 'k_twice', -0.9]]
    refused = {   # case: (study, words of its error)
        'contradicting correlations': (ParameterStudySpec(three, correlations=contradicting), 'eigenvalue -0.8'),
        'spread 0': (ParameterStudySpec([VariedParameterSpec('k_fit', spread=0.0)]), 'spread must be > 0'),
        'no spread': (ParameterStudySpec([VariedParameterSpec('k_fit')]), 'give its spread'),
        'unknown parameter': (ParameterStudySpec([VariedParameterSpec('x_none', spread=1.0)]), 'not a model parameter'),
        'unknown limit': (ParameterStudySpec(_tolerances(), limits=[ResultLimitSpec('none', 1.0)]),
                          'not a derived value'),
        'list lengths': (ParameterStudySpec([lists[0], VariedParameterSpec('Q_heat', values=[1.0])], 'list'),
                         'same number'),
        'huge grid': (ParameterStudySpec([VariedParameterSpec(name, values=[1.0] * 100) for name in names], 'grid'),
                      'more than')}
    for label, (study, words) in refused.items():
        answer, errors, _, _ = resolved(study)
        checks.add(label, answer is None and any(words in error for error in errors), errors)
    errors = resolved(ParameterStudySpec(_tolerances()),
                      lambda spec: setattr(spec.study, 'sweep', SweepSpec('k_fit', [1.0])))[1]
    checks.add('with a sweep', any('sweep' in error for error in errors), errors)
    warnings = resolved(ParameterStudySpec(three))[2]
    checks.add('dependent parameter', any('k_twice' in text and 'k_fit' in text for text in warnings), warnings)
    warnings = resolved(ParameterStudySpec([VariedParameterSpec('k_fit', spread=1.0)]))[2]
    checks.add('sign change', any('0.023' in text for text in warnings), warnings)

    study = ParameterStudySpec(
        [VariedParameterSpec('k_fit', 'truncated_normal', 0.07, True, '-3 sigma', 'k_fit + 1', [1.0, '2*k_fit']),
         VariedParameterSpec('Q_heat', 'uniform', 'Q_heat/10')],
        correlations=[['k_fit', 'Q_heat', 0.5]], corners=[CornerSpec('hot', {'k_fit': '-3 sigma', 'Q_heat': 6e7})],
        limits=[ResultLimitSpec('rise_max', None, 20.0)])
    spec = _slab_spec(study)
    checks.add('json', ModelSpec.from_dict(spec.to_dict()).study == spec.study)
    for method in ('monte_carlo', 'corners', 'grid'):
        for attribute, _, text_of, parse, _, _ in shown_tables(method):
            parsed, problem = parse(text_of(study))
            again = ParameterStudySpec(**{'parameters' if attribute in ('tolerances', 'values') else attribute: parsed})
            checks.add(f'text {attribute} ({method})', problem is None and text_of(again) == text_of(study),
                       problem or text_of(again))
    spec.rename_parameter('k_fit', 'k_new', get_registry())
    renamed = spec.study.parameter_study
    checks.add('rename', renamed.parameters[0].name == 'k_new' and renamed.parameters[0].upper == 'k_new + 1'
               and renamed.parameters[0].lower == '-3 sigma' and renamed.correlations[0][0] == 'k_new'
               and 'k_new' in renamed.corners[0].values, repr(renamed))
    return checks.result()


def _check_beside(_results):
    """Two parameter sets, the first computed in a helper process: table and kept fields to the last digit, and the log
    in its order, as one after another."""
    from .study import LogEvent, RunControl, StudyFinished, release_session, run_study
    checks, found = SubChecks(), {}
    for jobs in (1, 2):
        spec, events = _slab_spec(ParameterStudySpec([VariedParameterSpec('k_fit', values=[1.0, 3.0])], 'list',
                                                     nominal_run=False)), []
        release_session(None, run_study(spec, events.append, RunControl(live_results=False, keep_solutions=False,
                                                                        jobs=jobs)))
        summary = events[-1].summary if isinstance(events[-1], StudyFinished) else {}
        study = summary.get('parameter_study') or {}
        found[jobs] = {
            'rises': study.get('table', {}).get('derived', {}).get('rise_max'),
            'fields': [[field.values.tobytes() for snapshot in run for field in snapshot.fields.values()]
                       for run in summary.get('run_snapshots') or ()],
            'runs in the log': [event.message for event in events
                                if isinstance(event, LogEvent) and event.message.startswith('parameter study, run')]}
        found[jobs, 'parallel'] = (summary.get('run_times') or {}).get('parallel')
    checks.add('a helper computed one case', (found[2, 'parallel'] or {}).get('cases') == 1
               and found[1, 'parallel'] is None, value=found[2, 'parallel'])
    for name, serial in found[1].items():
        checks.add(f'same {name}', len(serial or ()) == 2 and found[2][name] == serial)
    return checks.result()


SAMPLING_SELFTEST_CASES = (
    SelfTestCase('parameter_study_samples', 'Parameter study samples',
                 'Seeded Monte Carlo and Latin hypercube samples: moments, correlation (4 standard errors) and strata; '
                 'normal, uniform, truncated normal and lognormal quantiles against closed forms (no model run)',
                 dict, _check_samples),
    SelfTestCase('parameter_study_statistics', 'Parameter study statistics',
                 'Mean, deviation, percentiles, Wilson interval, regression of an exact plane, the yield with '
                 'failed and not converged runs, missed limits and lines of a grid (no model run)', dict, _check_statistics),
    SelfTestCase('parameter_study_sets', 'Parameter study sets',
                 'Corner, grid and list runs, refusals and warnings, JSON round trip, renames and the text tables '
                 'of the form (no model run)', dict, _check_sets),
    SelfTestCase('parameter_study_slab', 'Parameter study of a heat slab',
                 f'1D heat slab of {_CELLS} cells, rise Q L^2 / (2 k): {_SAMPLES} correlated samples and a corner '
                 'against the closed form at the same parameters, spread and yield (cpu)', _run_specs, _check_runs),
    SelfTestCase('parameter_study_beside', 'Cases of a study in two processes',
                 'A heat slab at two conductivities with jobs = 2, one of them in a helper process: results, kept fields '
                 'and log equal to one after another (cpu)', dict, _check_beside),
)
