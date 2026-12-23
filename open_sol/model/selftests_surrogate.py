"""Self-tests of the surrogate models of parameter studies (model.surrogate, surrogate_study, surrogate_search): CPU
checks against closed forms, explicit refits and known functions; one case runs a tiny model through api."""
import json
import math

import numpy as np

from ..core.model_check import ModelCheck
from .schema import SelfTestCase
from .selftest_helpers import SubChecks

_ROUND_OFF = 1e-8     # dense algebra of a few dozen points at a noise ratio >= 1e-4, with a generous margin
_KERNELS, _TRENDS = ('matern52', 'squared_exponential'), ('constant', 'linear')


def _hypercube(count, dimensions, seed):
    """(count, dimensions) Latin hypercube in the unit cube."""
    from .sampling import normal_cdf, normal_scores
    return normal_cdf(normal_scores('latin_hypercube', count, np.eye(dimensions), seed))


def _smooth(points):
    return np.sin(3.0 * points[:, 0]) + points[:, 1] ** 2 + points[:, 0] * points[:, 1]


def _quiet():
    """(ModelCheck that refuses, the list its warnings go to)."""
    texts = []
    return ModelCheck('error', texts.append), texts


# ---- regression ----
def _check_regression(_results):
    """Likelihood and its gradient, leave-one-out errors, interpolation, blocks, added points, gradient of the mean and
    joint covariance of the Gaussian process."""
    from .surrogate import (GaussianProcess, correlation, fit_gaussian_process, negative_log_likelihood,
                            squared_differences, trend_basis)
    checks = SubChecks()
    points = _hypercube(14, 2, 1)
    values = _smooth(points) + 0.05 * np.random.default_rng(2).standard_normal(14)
    scales, ratio, step = np.array([0.4, 0.9]), 1e-3, 1e-5
    logs, squares = np.log([*scales, ratio]), squared_differences(points)
    for kernel in _KERNELS:
        for trend in _TRENDS:
            name, basis = f'{kernel}, {trend}', trend_basis(points, trend)

            def objective(shifted, basis=basis, kernel=kernel):
                return negative_log_likelihood(shifted, squares, basis, values, kernel)
            value, gradient = objective(logs)
            # the textbook formula, with explicit inverses
            matrix = correlation(kernel, np.sum(((points[:, None] - points) / scales) ** 2, axis=2))[0]
            inverse = np.linalg.inv(matrix + ratio * np.eye(14))
            normal = basis.T @ inverse @ basis
            projected = inverse - inverse @ basis @ np.linalg.inv(normal) @ basis.T @ inverse
            degrees = 14 - basis.shape[1]
            variance = values @ projected @ values / degrees
            expected = 0.5 * (degrees * (math.log(2.0 * math.pi * variance) + 1.0) - np.linalg.slogdet(inverse)[1]
                              + np.linalg.slogdet(normal)[1])
            checks.add_error(f'{name}: likelihood', abs(value - expected), _ROUND_OFF)
            # central differences: truncation ~ step^2, round-off ~ 1e-13 / step
            differences = [(objective(logs + shift)[0] - objective(logs - shift)[0]) / (2.0 * step)
                           for shift in step * np.eye(3)]
            checks.add_error(f'{name}: gradient', np.max(np.abs(gradient - differences)) / np.max(np.abs(gradient)),
                             1e-5)
            # leave one out in closed form against refits without the point, at the same hyper-parameters
            process = GaussianProcess(points, values, kernel, trend, scales, ratio)
            errors, deviations = process.leave_one_out()
            worst = 0.0
            for index in range(14):
                others = np.arange(14) != index
                refit = GaussianProcess(points[others], values[others], kernel, trend, scales, ratio,
                                        process.signal_variance)
                mean, std = refit.predict(points[index:index + 1])
                worst = max(worst, abs(values[index] - mean[0] - errors[index]),
                            abs(math.hypot(std[0], process.noise_std) - deviations[index]))
            checks.add_error(f'{name}: leave one out', worst, _ROUND_OFF)

            targets = _hypercube(9, 2, 3)
            mean, std = process.predict(targets)
            grown = GaussianProcess(points[:10], values[:10], kernel, trend, scales, ratio,
                                    process.signal_variance).extended(points[10:], values[10:]).predict(targets)
            checks.add_error(f'{name}: added points', max(np.max(np.abs(grown[0] - mean)),
                                                          np.max(np.abs(grown[1] - std))), _ROUND_OFF)
            joint_mean, covariance = process.covariance(targets)
            checks.add_error(f'{name}: covariance', max(np.max(np.abs(joint_mean - mean)),
                                                        np.max(np.abs(np.diagonal(covariance) - std ** 2))), _ROUND_OFF)
            slopes = np.column_stack([(process.mean(targets + shift) - process.mean(targets - shift)) / (2.0 * step)
                                      for shift in step * np.eye(2)])
            checks.add_error(f'{name}: gradient of the mean', np.max(np.abs(process.mean_gradient(targets) - slopes)),
                             1e-5)

    points = _hypercube(40, 2, 4)
    values = _smooth(points)
    process = fit_gaussian_process(points, values, noise='none')
    mean, std = process.predict(points)
    # the misfit is q |Q y| <= sqrt(q y^T Q y) = noise_std sqrt(n - p), with q at its floor
    checks.add_error('interpolation', np.max(np.abs(mean - values)), process.noise_std * math.sqrt(40 - 3))
    checks.add('noise floor', process.noise_std < 1e-3, process.noise_std)
    checks.add_error('uncertainty at the points', np.max(std), 1e-2)
    many = np.random.default_rng(5).random((100_050, 2))   # two prediction blocks
    mean, _ = process.predict(many)
    checks.add_error('between the points', math.sqrt(np.mean((mean - _smooth(many)) ** 2)), 0.02)
    checks.add_error('blocks', np.max(np.abs(mean[-60:] - process.predict(many[-60:])[0])), 1e-8)
    fitted = fit_gaussian_process(points, values + 0.1 * np.random.default_rng(6).standard_normal(40))
    checks.add('noise found', 0.05 < fitted.noise_std < 0.2, fitted.noise_std)   # 0.1 +- 11 % (1 / sqrt(2 x 40))
    return checks.result()


# ---- yield, sensitivity ----
def _check_uses(_results):
    """Sobol indices of the Ishigami function and of a line, the yield of a line with correlated normal parameters, the
    optimum with and without a limit."""
    from .sampling import Marginal, correlation_matrix, normal_cdf, normal_scores
    from .surrogate_study import fit_surrogate, sobol_indices
    checks = SubChecks()

    def against(name, record, first, total):
        """Within 4 standard errors (+ 0.002 where one is nearly 0), the errors themselves small."""
        for key, expected in (('first', first), ('total', total)):
            for parameter, value in expected.items():
                entry = record['parameters'][parameter]
                checks.add_error(f'{name}: {key} {parameter}', abs(entry[key] - value),
                                 4.0 * entry[f'{key}_error'] + 0.002)
                checks.add_bound(f'{name}: {key} {parameter} error', entry[f'{key}_error'], 0.03)
    # sin x1 + a sin^2 x2 + b x3^4 sin x1, x uniform in [-pi, pi]
    a, b = 7.0, 0.1
    alone_1, alone_2 = 0.5 * (1.0 + b * math.pi ** 4 / 5.0) ** 2, a ** 2 / 8.0
    together = 8.0 * b ** 2 * math.pi ** 8 / 225.0
    variance = alone_1 + alone_2 + together
    record = sobol_indices(
        lambda x: np.sin(x[:, 0]) * (1.0 + b * x[:, 2] ** 4) + a * np.sin(x[:, 1]) ** 2,
        {name: Marginal('uniform', 0.0, math.pi) for name in ('x1', 'x2', 'x3')})
    against('Ishigami', record, {'x1': alone_1 / variance, 'x2': alone_2 / variance, 'x3': 0.0},
            {'x1': (alone_1 + together) / variance, 'x2': alone_2 / variance, 'x3': together / variance})
    checks.add_relative('Ishigami: variance', record['variance'], variance, 0.05)

    # y = 3 + 2 a - b of 30 runs: the linear trend is exact, so only the sampling errors remain
    marginals = {'a': ('normal', 1.0, 0.2), 'b': ('normal', 0.0, 0.5)}
    scores = normal_scores('latin_hypercube', 30, correlation_matrix(('a', 'b'), []), 1)
    runs = {'a': 1.0 + 0.2 * scores[:, 0], 'b': 0.5 * scores[:, 1]}
    line = fit_surrogate(runs, {'y': 3.0 + 2.0 * runs['a'] - runs['b']}, marginals, [['a', 'b', 0.5]],
                         {'y': (4.5, 5.2)})
    spread = math.sqrt(4.0 * 0.04 + 0.25 - 4.0 * 0.5 * 0.2 * 0.5)
    expected = float(normal_cdf(0.2 / spread) - normal_cdf(-0.5 / spread))
    answer = line.yield_estimate()
    record = answer['results']['y']
    checks.add_error('yield', abs(record['fraction'] - expected), 4.0 * math.sqrt(expected * (1.0 - expected) / 1e5))
    checks.add('yield: interval', record['interval'][0] < record['fraction'] < record['interval'][1]
               and record['interval'][1] - record['interval'][0] < 0.01
               and record['model_interval'][1] - record['model_interval'][0] < 1e-6, answer)
    checks.add('yield: all limits', answer['all']['fraction'] == record['fraction'])
    checks.add_raises('indices of correlated parameters', line.sensitivity)
    line.correlations = []
    share = 0.16 / 0.41
    against('line', line.sensitivity()['y'], {'a': share, 'b': 1.0 - share}, {'a': share, 'b': 1.0 - share})

    # a coarse surrogate: its own uncertainty enters the interval
    model_check, _ = _quiet()
    points = _hypercube(9, 2, 7)
    box = {'a': ('uniform', 0.5, 0.5), 'b': ('uniform', 0.5, 0.5)}
    coarse = fit_surrogate({'a': points[:, 0], 'b': points[:, 1]},
                           {'y': np.sin(5.0 * points[:, 0]) + points[:, 1] ** 2}, box, limits={'y': (None, 0.5)},
                           trend='constant', model_check=ModelCheck('warning', lambda text: None))
    low, high = coarse.yield_estimate(points=20_000)['all']['model_interval']
    checks.add('yield: uncertain surrogate', high - low > 1e-3, [low, high])

    points = _hypercube(30, 2, 8)
    bowl = fit_surrogate({'a': points[:, 0], 'b': points[:, 1]},
                         {'f': (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.6) ** 2, 'c': 2.0 * points[:, 0]},
                         kernel='squared_exponential', model_check=model_check)
    for label, limits, target in (('optimum', None, (0.3, 0.6)),
                                  ('optimum in a limit', {'c': (1.0, None)}, (0.5, 0.6))):
        found = bowl.optimum('f', limits=limits)
        checks.add_error(label, max(abs(found['parameters']['a'] - target[0]),
                                    abs(found['parameters']['b'] - target[1])), 0.03, found=found)
        checks.add(f'{label}: feasible', found['feasible'])
    checks.add('no feasible point', not bowl.optimum('f', limits={'c': (3.0, None)})['feasible'])
    return checks.result()


# ---- from a study, files, refusals ----
def _report():
    """A parameter study report of 26 runs: the nominal one, 25 samples of which one failed and one did not converge;
    results 'line' and 'grown' = exp(2 a + b)."""
    points = np.vstack([[0.5, 0.5], _hypercube(25, 2, 9)])
    a, b = points.T
    line, grown = 1.0 + a - 3.0 * b, np.exp(2.0 * a + b)
    status = ['completed'] * 26
    status[4], status[7] = 'failed', 'not_converged'
    line[7] = 1e3   # must not be used
    line, grown = line.tolist(), grown.tolist()
    line[4] = grown[4] = 'nan'   # as read from a JSON file
    return {'names': ['a', 'b'], 'nominal': {'a': 0.5, 'b': 0.5}, 'correlations': [],
            'distributions': {'a': {'distribution': 'uniform', 'spread': 0.5, 'lower': None, 'upper': None},
                              'b': {'distribution': 'truncated_normal', 'spread': 0.2, 'lower': 0.0, 'upper': None}},
            'yield': {'results': {'line': {'lower': None, 'upper': 2.0}}},
            'table': {'status': status, 'parameters': {'a': a.tolist(), 'b': b.tolist()},
                      'derived': {'line': line, 'grown': grown}}}


def _check_study(_results):
    """A surrogate from a study report with failed runs: counts, values, the logarithm, the extrapolation flag, JSON
    round trip, refusals and warnings."""
    from .surrogate_study import Surrogate, fit_surrogate, surrogate_from_report
    checks = SubChecks()
    surrogate = surrogate_from_report(_report(), log='grown')
    quality = surrogate.quality()
    checks.add('runs', all(quality[name]['samples'] == 24 and quality[name]['left_out'] == 2
                           for name in ('line', 'grown')), quality)
    checks.add_bound('Q^2', quality['line']['q2'], 1.0 - 1e-9, at_least=True)
    checks.add('taken over', surrogate.limits == {'line': (None, 2.0)} and surrogate.marginals['b'].lower == 0.0
               and surrogate.marginals['a'].nominal == 0.5)
    targets = {'a': np.array([0.4, 0.6, 2.0]), 'b': 0.45}
    predicted = surrogate.predict(targets)
    checks.add_error('line', np.max(np.abs(predicted['line']['mean'] - (1.0 + targets['a'] - 1.35))), 1e-6)
    grown = np.exp(2.0 * targets['a'] + 0.45)
    checks.add_error('logarithm', np.max(np.abs(predicted['grown']['mean'] / grown - 1.0)), 1e-6)
    checks.add_error('gradient', np.max(np.abs(surrogate.gradient(targets, 'grown')['a'] / (2.0 * grown) - 1.0)), 1e-5)
    checks.add('extrapolated', predicted['line']['extrapolated'].tolist() == [False, False, True])
    errors = surrogate.leave_one_out('line')
    checks.add('leave one out rows', len(errors['runs']) == 24 and not {4, 7} & set(errors['runs'].tolist())
               and np.max(np.abs(errors['predicted'] - errors['values'])) < 1e-6)

    # exact up to the order of operations of the same factorisation
    again = Surrogate.from_dict(json.loads(json.dumps(surrogate.to_dict(), allow_nan=False)))
    reread = again.predict(targets, include_noise=True)
    kept = surrogate.predict(targets, include_noise=True)
    checks.add_error('file', max(np.max(np.abs(reread[name][key] / kept[name][key] - 1.0))
                                 for name in kept for key in ('mean', 'std')), 1e-10)
    checks.add('file: settings', again.limits == surrogate.limits and again.marginals == surrogate.marginals
               and again.quality()['line']['left_out'] == 2)
    checks.add_raises('foreign file', lambda: Surrogate.from_dict({'format': 'other'}))

    points = _hypercube(30, 2, 10)
    runs = {'a': points[:, 0], 'b': points[:, 1]}
    line = points[:, 0]
    for label, arguments in {
            'too few runs': ({'a': points[:6, 0], 'b': points[:6, 1]}, {'y': points[:6, 0]}),
            'constant result': (runs, {'y': np.ones(30)}),
            'constant parameter': ({**runs, 'c': np.ones(30)}, {'y': line}),
            'complex result': (runs, {'y': line * 1j}),
            'curve': (runs, {'y': np.ones((30, 5))}),
            'dependent parameters': ({'a': line, 'b': 2.0 * line}, {'y': line ** 2}),
            'every run failed': (runs, {'y': np.full(30, math.nan)})}.items():
        checks.add_raises(label, lambda arguments=arguments: fit_surrogate(*arguments))
    checks.add_raises('logarithm of negative values', lambda: fit_surrogate(runs, {'y': line - 0.5}, log='y'))
    checks.add_raises('yield without distributions',
                      lambda: fit_surrogate(runs, {'y': line}).yield_estimate({'y': (0.2, None)}))

    # values without any relation to the parameters: Q^2 near or below 0
    noise = {'y': np.random.default_rng(11).standard_normal(30)}
    box = {'a': ('uniform', 0.5, 0.5), 'b': ('uniform', 0.5, 0.5)}
    model_check, texts = _quiet()
    poor = fit_surrogate(runs, noise, box, limits={'y': (0.0, None)}, model_check=model_check)
    checks.add('poor fit warns', any('Q^2' in text for text in texts), texts)
    checks.add_raises('yield of a poor fit', poor.yield_estimate)
    checks.add_raises('indices of a poor fit', poor.sensitivity)
    texts = []
    poor.model_check = ModelCheck('warning', texts.append)
    fraction = poor.yield_estimate(points=2000)['all']['fraction']
    checks.add('overridden', 0.0 <= fraction <= 1.0 and any('Running anyway' in text for text in texts), texts)
    return checks.result()


# ---- search ----
def _branin(rows):
    """Three minima of 0.397887 in x1 -5 .. 10, x2 0 .. 15; up to 308 elsewhere."""
    x1, x2 = np.asarray(rows).T
    return ((x2 - 5.1 / (4.0 * math.pi ** 2) * x1 ** 2 + 5.0 / math.pi * x1 - 6.0) ** 2
            + 10.0 * (1.0 - 1.0 / (8.0 * math.pi)) * np.cos(x1) + 10.0)


def _searched(search, evaluations, outputs):
    """Run a search for at most `evaluations` evaluations of outputs(rows) -> {result: values}."""
    while search.samples.shape[0] < evaluations:
        rows = search.ask()
        if search.finished:
            break
        search.tell(rows, outputs(rows))
    return search


def _check_search(_results):
    """Expected improvement against its integral; the search on the Branin function, with a limit and with a region
    where every run fails; batches and refusals."""
    from .surrogate import interval_probability, log_expected_improvement
    from .surrogate_search import SurrogateSearch
    checks = SubChecks()
    mean, std = 1.5, 0.3
    for z in (2.0, 0.0, -0.9, -1.1, -8.0, -49.0, -60.0):
        # E[max(best - X, 0)] = std phi(z) int_0^inf t exp(z t - t^2 / 2) dt, z = (best - mean) / std
        t = np.linspace(0.0, 40.0 / (1.0 + abs(z)), 200_001)
        integral = np.trapezoid(t * np.exp(z * t - 0.5 * t ** 2), t)
        expected = math.log(std * integral) - 0.5 * z ** 2 - 0.5 * math.log(2.0 * math.pi)
        value = log_expected_improvement(np.array([mean]), np.array([std]), mean + z * std)
        checks.add_error(f'expected improvement at z = {z:g}', abs(float(value[0]) - expected), 1e-5)
    certain = np.exp(log_expected_improvement(np.array([1.0, 3.0]), np.zeros(2), 2.0))
    checks.add('expected improvement without uncertainty', np.allclose(certain, [1.0, 0.0], atol=1e-12),
               certain.tolist())
    checks.add_relative('interval probability', interval_probability(0.0, 1.0, 8.0, math.inf),
                        0.5 * math.erfc(8.0 / math.sqrt(2.0)), 1e-10)

    bounds = {'x1': (-5.0, 10.0), 'x2': (0.0, 15.0)}
    search = _searched(SurrogateSearch(bounds, 'f', initial=12, tolerance=1e-6, seed=1), 40,
                       lambda rows: {'f': _branin(rows)})
    # 0.1 = 3e-4 of the range of the function (uncalibrated)
    checks.add_error('Branin minimum', search.best()['values']['f'] - 0.39788735772973816, 0.1, best=search.best(),
                     evaluations=search.samples.shape[0])

    # largest -(a + b) with a b >= 1/4 in the unit square: -1 at a = b = 1/2
    unit = {'a': (0.0, 1.0), 'b': (0.0, 1.0)}
    search = _searched(SurrogateSearch(unit, 'f', 'maximize', {'c': (0.25, None)}, initial=10, tolerance=1e-6,
                                       seed=2), 30, lambda rows: {'f': -rows.sum(axis=1), 'c': rows.prod(axis=1)})
    best = search.best()
    checks.add('limit met', best is not None and best['values']['c'] >= 0.25, best)
    checks.add_error('optimum in a limit', math.inf if best is None else -1.0 - best['values']['f'], 0.05)

    # the minimum at a = 0.7 lies where every run fails (a > 1/2): the best computable value is 0.04 at a = 1/2
    def failing(rows):
        value = (rows[:, 0] - 0.7) ** 2 + (rows[:, 1] - 0.4) ** 2
        return {'f': np.where(rows[:, 0] > 0.5, math.nan, value)}
    search = _searched(SurrogateSearch(unit, 'f', initial=10, tolerance=1e-6, seed=3), 30, failing)
    checks.add_error('failing region', search.best()['values']['f'] - 0.04, 0.05,
                     failed=int(np.count_nonzero(~search.usable())))

    search = SurrogateSearch(unit, 'f', initial=8, seed=4)
    rows = search.ask(8)
    search.tell(rows, {'f': _smooth(rows)})
    batch = search.ask(3)
    distances = np.linalg.norm(batch[:, None] - batch, axis=2)[np.triu_indices(3, 1)]
    checks.add('batch', batch.shape == (3, 2) and np.min(distances) > 1e-3 and np.all((batch >= 0.0) & (batch <= 1.0)),
               batch.tolist())
    checks.add_raises('run outside the bounds', lambda: search.tell([[2.0, 0.0]], {'f': [1.0]}))
    checks.add_raises('bounds the wrong way round', lambda: SurrogateSearch({'a': (1.0, 0.0)}, 'f'))
    checks.add_raises('too small initial design', lambda: SurrogateSearch(unit, 'f', initial=3))
    checks.add_raises('unknown goal', lambda: SurrogateSearch(unit, 'f', goal='lowest'))
    return checks.result()


# ---- model runs ----
def _slab_specs():
    """The heat slab of selftests_sampling (rise Q L^2 / 2 k) sampled at k 5 %, Q +-10 %."""
    from .selftests_sampling import _slab_spec, _tolerances
    from .spec import ParameterStudySpec
    return {'slab': _slab_spec(ParameterStudySpec(_tolerances(), 'latin_hypercube', samples=12, seed=1))}


def _check_slab(results_by_name):
    """Results.surrogate, its file, and optimize_parameters on a range of k that validation refuses in part."""
    import tempfile
    from pathlib import Path

    from .. import api
    from .selftests_sampling import _CONDUCTIVITY, _SOURCE, _rise, _slab_spec
    checks = SubChecks()
    surrogate = results_by_name['slab'].surrogate(log='rise_max')
    # a study's Q +- 10 % and k +- 5 % (normal): log Q - log k is smooth, 13 runs give it far better than 1e-3
    points = {'k_fit': np.array([0.96, 1.0, 1.05]) * _CONDUCTIVITY, 'Q_heat': np.array([1.05, 1.0, 0.94]) * _SOURCE}
    exact = _rise(points['Q_heat'], points['k_fit'])
    checks.add_error('prediction', np.max(np.abs(surrogate.predict(points)['rise_max']['mean'] / exact - 1.0)), 1e-3)
    share = surrogate.yield_estimate({'rise_max': (None, _rise(_SOURCE, _CONDUCTIVITY))}, points=20_000)
    # P(Q / Q0 <= k / k0) = 1/2: both distributions are symmetric about their nominal value
    checks.add_error('yield', abs(share['all']['fraction'] - 0.5), 4.0 * math.sqrt(0.25 / 20_000) + 1e-3)
    with tempfile.TemporaryDirectory() as directory:
        path = api.save_surrogate(surrogate, Path(directory) / 'slab.json')
        read = api.load_surrogate(path).predict(points)['rise_max']['mean']
        checks.add_error('file', np.max(np.abs(read / surrogate.predict(points)['rise_max']['mean'] - 1.0)), 1e-10)
        bounds = {'k_fit': (-0.5 * _CONDUCTIVITY, 2.0 * _CONDUCTIVITY), 'Q_heat': (_SOURCE, 2.0 * _SOURCE)}
        record = api.optimize_parameters(_slab_spec(), bounds, 'rise_max', Path(directory) / 'search', evaluations=14,
                                         initial=8, batch=2, log='rise_max', seed=2)
        status, table = np.array(record['table']['status']), record['table']
        negative = np.array(table['parameters']['k_fit']) <= 0.0
        checks.add('failed runs', negative.any() and np.array_equal(status == 'failed', negative), table['status'])
        checks.add('runs', len(status) == record['evaluations'] <= 14 and record['surrogate_file'] is not None,
                   record['stop_reason'])
        # the minimum is the corner k = 2 k0, Q = Q0: half the nominal rise
        checks.add_error('optimum', record['best']['values']['rise_max'] / _rise(_SOURCE, 2.0 * _CONDUCTIVITY) - 1.0,
                         0.02, best=record['best'])
        again = api.optimize_parameters(_slab_spec(), bounds, 'rise_max', Path(directory) / 'more', evaluations=1,
                                        initial=8, log='rise_max', start=record)
        checks.add('continued', again['evaluations'] <= 1 and again['table']['kind'].count('start') == len(status)
                   and again['best']['values']['rise_max'] <= record['best']['values']['rise_max'], again['best'])
    return checks.result()


SURROGATE_SELFTEST_CASES = (
    SelfTestCase('surrogate_regression', 'Surrogate regression',
                 'Gaussian process with both kernels and trends: likelihood against explicit inverses, its gradient '
                 'against differences, leave-one-out errors against refits, added points, covariance, interpolation of '
                 'noise-free data, prediction in blocks, the fitted noise (no model run)', dict, _check_regression),
    SelfTestCase('surrogate_uses', 'Surrogate yield and sensitivity',
                 'Sobol indices of the Ishigami function and of a line against closed forms (4 standard errors), the '
                 'yield of a line with correlated normal parameters against the normal distribution, optima with and '
                 'without a limit (no model run)', dict, _check_uses),
    SelfTestCase('surrogate_study', 'Surrogate of a parameter study',
                 'From a study report with failed runs: counts, exact line and exponential, extrapolation flag, JSON '
                 'round trip, refusals, warnings and their override (no model run)', dict, _check_study),
    SelfTestCase('surrogate_search', 'Search with a surrogate',
                 'Expected improvement against its integral; minimum of the Branin function in 40 evaluations, an '
                 'optimum on a limit and one beside a region where every run fails (no model run)', dict,
                 _check_search),
    SelfTestCase('surrogate_slab', 'Surrogate and search with model runs',
                 'Heat slab of 10 cells: surrogate of 12 sampled runs against the closed form, its yield and file, '
                 'then the lowest rise in at most 14 runs over a range in which negative conductivities are refused, '
                 'and that search continued (cpu)', _slab_specs, _check_slab),
)
