"""Surrogate of a parameter study: one Gaussian process per derived value (model.surrogate) over the study's parameters
in their own units, with its leave-one-out quality, prediction, yield, Sobol indices and optimum, and its JSON form.
The runs that failed, did not converge or gave no finite value are left out and counted."""
import math

import numpy as np

from ..core.model_check import SCRIPT_STRICT
from .parameter_study import RUN_STATES
from .sampling import (CONFIDENCE, DISTRIBUTIONS, Marginal, correlation_matrix, is_semidefinite, normal_scores,
                       wilson_interval)
from .surrogate import (FITTED_NOISE, LINEAR, MATERN, GaussianProcess, fit_gaussian_process,
                        interval_probability, maximise, squared_differences)

FILE_FORMAT, FILE_VERSION = 'open_sol.surrogate', 1
MAX_SAMPLES = 2000          # runs per result: about 1 s per likelihood evaluation, hundreds of them per fit
POOR_Q2, GOOD_Q2 = 0.5, 0.9  # below: yield and indices refused, a warning
_OVERCONFIDENT = 2.0        # rms standardised leave-one-out error reported as a too small predicted deviation
_LIMIT_SLACK = 1e-9         # of the spread of a result: a limit missed by less counts as met by a predicted mean
_EDGE_SLACK = 1e-9          # of the sampled range: a point this far beyond it is still inside
_WARNED_OUTSIDE = 0.2       # share of the yield's points outside the sampled ranges that is reported
_BOOTSTRAPS = 200           # resamplings behind the standard errors of the Sobol indices


class _Output:
    """The regression of one result: z = (y - offset) / scale, or of log y; used: the runs it knows; lower / upper:
    their range per scaled parameter."""

    def __init__(self, name, used, points, values, log, regress):
        """regress(points, z) -> GaussianProcess of the used runs."""
        self.name, self.used, self.log = name, used, log
        values = values[used]
        if log and not np.all(values > 0.0):
            raise ValueError(f'{name!r}: log needs values > 0, the runs give down to {float(values.min()):g}')
        modelled = np.log(values) if log else values
        self.offset, self.scale = 0.0, 1.0
        if values.size > 1:
            self.offset, self.scale = float(modelled.mean()), float(modelled.std(ddof=1))
            if not self.scale > 1e-12 * float(np.max(np.abs(modelled))):
                raise ValueError(f'{name!r} does not vary over the runs: there is nothing to fit')
        self.lower, self.upper = points[used].min(axis=0), points[used].max(axis=0)
        if not np.all(self.upper > self.lower):
            raise ValueError(f'{name!r}: a parameter does not vary over the runs it is known for')
        self.process = regress(points[used], (modelled - self.offset) / self.scale)

    def modelled(self, value) -> float:
        """z of a value of the result or a limit (+-inf allowed); a value <= 0 of a log result is -inf."""
        if self.log:
            value = math.log(value) if value > 0.0 else -math.inf
        return (value - self.offset) / self.scale

    def limits(self, limits) -> tuple:
        """z of (lower or None, upper or None)."""
        lower, upper = limits
        return (self.modelled(-math.inf if lower is None else lower),
                self.modelled(math.inf if upper is None else upper))

    def physical(self, mean, std=0.0) -> tuple:
        """(value, deviation) in the unit of the result: of a log result the median exp(m) and half the +-1 sigma
        interval, exp(m) sinh(s)."""
        if not self.log:
            return self.offset + self.scale * mean, self.scale * std
        value = np.exp(self.offset + self.scale * mean)
        return value, value * np.sinh(self.scale * std)

    def outside(self, points) -> np.ndarray:
        """Per point whether a coordinate leaves the range of the used runs."""
        slack = _EDGE_SLACK * (self.upper - self.lower)
        return np.any((points < self.lower - slack) | (points > self.upper + slack), axis=1)


class Surrogate:
    """fit_surrogate / surrogate_from_report / from_dict build one. names: parameters; samples (n, d) and values
    {result: (n,), NaN = not usable} in their units; marginals {name: Marginal}, correlations [[name, name,
    coefficient]] and limits {result: (lower or None, upper or None)}: what yield_estimate and sensitivity use when not
    given."""

    def __init__(self, names, samples, values, outputs, scaling, marginals, correlations, limits, model_check):
        self.names, self.samples, self.values = names, samples, values
        self.outputs, self.scaling = outputs, scaling   # {result: _Output}, (lower (d,), upper (d,)) of u = 0 and 1
        self.marginals, self.correlations, self.limits = marginals, correlations, limits
        self.model_check = model_check

    @property
    def results(self) -> list:
        return list(self.outputs)

    # ---- points ----
    def _output(self, result) -> _Output:
        if result not in self.outputs:
            raise KeyError(f"no surrogate of {result!r}; results: {', '.join(self.outputs)}")
        return self.outputs[result]

    def scaled(self, points) -> np.ndarray:
        """Scaled coordinates of points (m, d) in parameter units."""
        lower, upper = self.scaling
        return (points - lower) / (upper - lower)

    def _points(self, parameters) -> np.ndarray:
        """(m, d) of {name: number or array} (every parameter, broadcast) or an array with the columns of names."""
        if isinstance(parameters, dict):
            _same_names(parameters, self.names, 'parameters')
            columns = np.broadcast_arrays(*(np.asarray(parameters[name], dtype=np.float64) for name in self.names))
            points = np.column_stack([column.ravel() for column in columns])
        else:
            points = np.atleast_2d(np.asarray(parameters, dtype=np.float64))
        if points.ndim != 2 or points.shape[1] != len(self.names):
            raise ValueError(f'expected one column per parameter ({", ".join(self.names)}), got shape {points.shape}')
        if not np.all(np.isfinite(points)):
            raise ValueError('the parameter values must be finite')
        return points

    # ---- prediction ----
    def predict(self, parameters, results=None, include_noise=False) -> dict:
        """{result: {'mean', 'std', 'extrapolated'}} arrays (m,) at parameters {name: number or array} or (m, d) in the
        order of names. std: the uncertainty of the surrogate, with include_noise also the scatter of a new run; a log
        result gives its median and half its +-1 sigma interval. extrapolated: outside the range of a parameter over the
        runs, where neither is to be trusted (a point inside every range but far from the runs, as with correlated
        samples, shows in std only)."""
        points = self.scaled(self._points(parameters))
        answer = {}
        for name in self._selected(results):
            output = self.outputs[name]
            mean, std = output.process.predict(points)
            if include_noise:
                std = np.hypot(std, output.process.noise_std)
            value, deviation = output.physical(mean, std)
            answer[name] = {'mean': value, 'std': deviation, 'extrapolated': output.outside(points)}
        return answer

    def gradient(self, parameters, result) -> dict:
        """{parameter: derivative (m,) of the predicted mean of result} in their units."""
        points = self.scaled(self._points(parameters))
        output, (lower, upper) = self._output(result), self.scaling
        slopes = output.scale * output.process.mean_gradient(points) / (upper - lower)
        if output.log:
            slopes = slopes * output.physical(output.process.mean(points))[0][:, None]
        return {name: slopes[:, index] for index, name in enumerate(self.names)}

    def _selected(self, results) -> list:
        if results is None:
            return self.results
        results = [results] if isinstance(results, str) else list(results)
        return [self._output(name).name for name in results]

    # ---- quality ----
    def leave_one_out(self, result) -> dict:
        """Every used run predicted from the others (closed form, the hyper-parameters kept): arrays 'runs' (0-based row
        of the study's table), 'values', 'predicted', 'standardised_error' (value - prediction over its predicted
        deviation; of the logarithm for a log result)."""
        output = self._output(result)
        errors, deviations = output.process.leave_one_out()
        return {'runs': np.flatnonzero(output.used), 'values': self.values[result][output.used],
                'predicted': output.physical(output.process.values - errors)[0],
                'standardised_error': errors / deviations}

    def quality(self) -> dict:
        """{result: {'samples', 'left_out' (runs without a usable value), 'q2' (1 - sum e^2 / sum (y - mean)^2 of the
        leave-one-out errors e: 1 = exact, <= 0 = no better than the mean), 'rms_error' (of e, in the unit of the
        result; relative for a log result), 'standardised_rms' (of e over its predicted deviation: about 1 when the
        predicted uncertainty is right, larger when it is too small), 'within_95' (share of e inside the predicted 95 %
        interval), 'noise_std' (unit as rms_error), 'length_scales' {parameter: in its unit; long = little effect
        beyond the trend}, 'log', 'jitter'}}. The hyper-parameters saw every run, so q2 is slightly optimistic with few
        runs."""
        lower, upper = self.scaling
        record = {}
        for name, output in self.outputs.items():
            process = output.process
            errors, deviations = process.leave_one_out()
            standardised = errors / deviations
            record[name] = {
                'samples': int(errors.size), 'left_out': int(output.used.size - errors.size),
                'q2': 1.0 - float(errors @ errors) / float(np.sum((process.values - process.values.mean()) ** 2)),
                'rms_error': output.scale * math.sqrt(float(np.mean(errors ** 2))),
                'standardised_rms': math.sqrt(float(np.mean(standardised ** 2))),
                'within_95': float(np.mean(np.abs(standardised) <= 1.959963984540054)),
                'noise_std': output.scale * process.noise_std,
                'length_scales': {parameter: float(length) for parameter, length in
                                  zip(self.names, process.length_scales * (upper - lower))},
                'log': output.log, 'jitter': process.jitter}
        return record

    def report_quality(self) -> None:
        """Warn about results the surrogate predicts badly."""
        for name, record in self.quality().items():
            if record['q2'] < GOOD_Q2:
                self.model_check.warn(
                    f"surrogate of {name!r}: Q^2 = {record['q2']:.3g} from {record['samples']} runs",
                    'it explains only this share of the spread in runs it has not seen; add runs, drop parameters '
                    'without effect or model the logarithm (log)')
            if record['standardised_rms'] > _OVERCONFIDENT:
                self.model_check.warn(
                    f"surrogate of {name!r}: its errors are {record['standardised_rms']:.2g} times the uncertainty it "
                    'predicts', 'std, yield intervals and proposals are too confident; add runs')

    def _require_quality(self, results, use) -> dict:
        """{result: q2}, refusing results the surrogate does not describe."""
        quality = self.quality()
        for name in results:
            q2 = quality[name]['q2']
            if not q2 >= POOR_Q2:
                self.model_check.refuse(
                    f"{use} of {name!r}: the surrogate does not describe it (Q^2 = {q2:.3g}, at least {POOR_Q2:g})",
                    'the numbers are mostly those of the fitted function, not of the model')
        return {name: quality[name]['q2'] for name in results}

    # ---- yield ----
    def _distributions(self, marginals, correlations, use):
        """({name: Marginal}, correlation matrix) of the given or kept ones."""
        merged = dict(self.marginals)
        merged.update(_marginals(marginals, self.names))
        missing = [name for name in self.names if name not in merged]
        if missing:
            raise ValueError(f"{use} needs the distribution of {', '.join(missing)}: marginals={{name: ('normal' | "
                             "'uniform' | 'lognormal', nominal, spread)} or a sampling.Marginal")
        pairs = self.correlations if correlations is None else _correlations(correlations, self.names)
        return merged, correlation_matrix(self.names, pairs)

    def yield_estimate(self, limits=None, marginals=None, correlations=None, points=100_000, joint_points=1000,
                       draws=400, seed=0) -> dict:
        """Share of devices within limits {result: (lower or None, upper or None)} for parameters distributed as
        marginals (each default: those of the study): Monte Carlo on the surrogate.

        fraction = mean over `points` random devices of P(within the limits), the probability of the normal
        distribution the surrogate predicts there (its noise left out: solver noise is no property of a device).
        interval (95 %) = fraction -+ the two uncertainties added in quadrature on each side: model_interval, the spread
        of the yields of `draws` functions drawn from the regression and evaluated together on the first joint_points
        devices (this finite number makes it slightly wide), and the Wilson interval of `points` devices. Results are
        taken as independent of each other at given parameters.
        -> {'confidence', 'points', 'results' {name: {'lower', 'upper', 'fraction', 'interval', 'model_interval'}},
        'all' (the same record of all limits together), 'outside_samples' (share of the devices outside the range of
        the runs), 'q2' {name: value}}. ValueError without limits or distributions; refused for a poor surrogate."""
        limits = self.limits if limits is None else _limits(limits, self.results)
        limits = {name: pair for name, pair in limits.items() if name in self.outputs}
        if not limits:
            raise ValueError('a yield needs limits={result: (lower or None, upper or None)}')
        for name, count in (('points', points), ('joint_points', joint_points), ('draws', draws)):
            if isinstance(count, bool) or not isinstance(count, int) or count < 20:
                raise ValueError(f'{name} must be a whole number of at least 20, got {count!r}')
        marginals, matrix = self._distributions(marginals, correlations, 'a yield')
        q2 = self._require_quality(limits, 'yield')
        scores = normal_scores('monte_carlo', points, matrix, seed)
        devices = self.scaled(np.column_stack([marginals[name].values(scores[:, index])
                                               for index, name in enumerate(self.names)]))
        joint_points, generator = min(joint_points, points), np.random.default_rng([seed, 1])
        joint, joint_inside, outside = np.ones(points), np.ones((draws, joint_points), dtype=bool), 0.0
        records = {}
        for name, pair in limits.items():
            output = self.outputs[name]
            lower, upper = output.limits(pair)
            probability = interval_probability(*output.process.predict(devices), lower, upper)
            drawn = output.process.draws(devices[:joint_points], draws, generator)
            inside = (drawn >= lower) & (drawn <= upper)
            joint *= probability
            joint_inside &= inside
            outside = max(outside, float(np.mean(output.outside(devices))))
            records[name] = {'lower': pair[0], 'upper': pair[1], **_yield_record(probability, inside)}
        if outside > _WARNED_OUTSIDE:
            self.model_check.warn(
                f'yield: {100.0 * outside:.0f} % of the devices lie outside the parameter ranges of the runs',
                'the surrogate extrapolates there; sample the parameters at least as wide as they spread')
        return {'confidence': CONFIDENCE, 'points': points, 'results': records,
                'all': _yield_record(joint, joint_inside), 'outside_samples': outside, 'q2': q2}

    # ---- sensitivity ----
    def sensitivity(self, results=None, marginals=None, samples=2 ** 14, seed=0) -> dict:
        """Sobol indices (sobol_indices) of the predicted mean of every result for independent parameters distributed as
        marginals (default: those of the study) -> {result: sobol_indices record + 'q2'}. The indices are those of the
        surrogate: 1 - q2 bounds roughly what it leaves out, which the standard errors do not hold. Refused for
        correlated parameters (the variance then does not split between them) and for a poor surrogate."""
        selected = self._selected(results)
        marginals, matrix = self._distributions(marginals, None, 'a sensitivity')
        if np.any(matrix != np.eye(len(self.names))):
            self.model_check.refuse('Sobol indices need independent parameters: the study has correlated ones',
                                    'the parameters are varied as if they were independent')
        q2 = self._require_quality(selected, 'sensitivity')

        def predicted(output):
            return lambda points: output.physical(output.process.mean(self.scaled(points)))[0]
        return {name: {**sobol_indices(predicted(self.outputs[name]), {key: marginals[key] for key in self.names},
                                       samples, seed), 'q2': q2[name]} for name in selected}

    # ---- optimum ----
    def optimum(self, result, goal='minimize', limits=None, bounds=None, seed=0) -> dict:
        """Parameters with the lowest or highest predicted mean of result, the means of the others within limits
        {result: (lower or None, upper or None)}, inside bounds {parameter: (lower, upper)} (default: the range of the
        runs) -> {'parameters' {name: value}, 'results' {name: {'mean', 'std', 'extrapolated'}}, 'feasible' (the limits
        are met; else the point that misses them least)}. Run the model there: it is a prediction."""
        sign = goal_sign(goal)
        output = self._output(result)
        limits = {} if limits is None else _limits(limits, self.results)
        lower, upper = output.lower, output.upper
        if bounds is not None:
            ends = _bounds(bounds, self.names)
            lower, upper = self.scaled(ends[0]), self.scaled(ends[1])
        constraints = [(self.outputs[name].process, *self.outputs[name].limits(pair)) for name, pair in limits.items()]

        def violation(points):
            missed = np.zeros(points.shape[0])
            for process, low, high in constraints:
                mean = process.mean(points)
                missed += np.maximum(low - mean, 0.0) + np.maximum(mean - high, 0.0)
            return np.where(missed > _LIMIT_SLACK, missed, 0.0)

        def score(unit):   # any point that meets the limits beats every one that does not
            points = lower + unit * (upper - lower)
            missed = violation(points)
            return np.where(missed > 0.0, -1e6 * (1.0 + missed), -sign * output.process.mean(points))
        runs = output.process
        seeds = (runs.points[np.argsort(sign * runs.values)[:10]] - lower) / (upper - lower)
        unit, _ = maximise(score, len(self.names), seeds, np.random.default_rng(seed))
        point = lower + unit * (upper - lower)
        ends = self.scaling
        values = {name: float(value) for name, value in zip(self.names, ends[0] + point * (ends[1] - ends[0]))}
        predicted = self.predict(values)
        return {'parameters': values,
                'results': {name: {'mean': float(entry['mean'][0]), 'std': float(entry['std'][0]),
                                   'extrapolated': bool(entry['extrapolated'][0])}
                            for name, entry in predicted.items()},
                'feasible': bool(violation(point[None, :])[0] == 0.0)}

    # ---- file ----
    def to_dict(self) -> dict:
        """JSON-able dict (from_dict): the runs, the hyper-parameters, the distributions and the limits."""
        lower, upper = self.scaling
        return {'format': FILE_FORMAT, 'version': FILE_VERSION,
                'parameters': {name: self.samples[:, index].tolist() for index, name in enumerate(self.names)},
                'scaling': {name: [float(lower[index]), float(upper[index])] for index, name in enumerate(self.names)},
                'results': {name: {
                    'values': [float(value) if math.isfinite(value) else None for value in self.values[name]],
                    'log': output.log, 'kernel': output.process.kernel, 'trend': output.process.trend,
                    'length_scales': output.process.length_scales.tolist(),
                    'noise_ratio': output.process.noise_ratio, 'signal_variance': output.process.signal_variance}
                    for name, output in self.outputs.items()},
                'marginals': {name: {'distribution': item.distribution, 'nominal': float(item.nominal),
                                     'spread': float(item.spread), 'lower': _finite_or_none(item.lower),
                                     'upper': _finite_or_none(item.upper)} for name, item in self.marginals.items()},
                'correlations': [list(pair) for pair in self.correlations],
                'limits': {name: list(pair) for name, pair in self.limits.items()}, 'quality': self.quality()}

    @staticmethod
    def from_dict(data, model_check=SCRIPT_STRICT) -> 'Surrogate':
        """The surrogate of to_dict, nothing fitted again ('quality' is not read); ValueError for anything else."""
        if not isinstance(data, dict) or data.get('format') != FILE_FORMAT:
            raise ValueError(f'not a surrogate (format {FILE_FORMAT!r} expected)')
        if data.get('version') != FILE_VERSION:
            raise ValueError(f"surrogate version {data.get('version')!r} is not {FILE_VERSION}")
        names = list(data['parameters'])
        samples = np.column_stack([np.asarray(data['parameters'][name], dtype=np.float64) for name in names])
        scaling = tuple(np.array([data['scaling'][name][end] for name in names], dtype=np.float64) for end in (0, 1))
        points = (samples - scaling[0]) / (scaling[1] - scaling[0])
        values, outputs = {}, {}
        for name, record in data['results'].items():
            values[name] = np.array([math.nan if value is None else value for value in record['values']],
                                    dtype=np.float64)

            def regress(used, modelled, record=record):
                return GaussianProcess(used, modelled, record['kernel'], record['trend'], record['length_scales'],
                                       record['noise_ratio'], record['signal_variance'])
            outputs[name] = _Output(name, np.isfinite(values[name]), points, values[name], record['log'], regress)
        return Surrogate(names, samples, values, outputs, scaling, _marginals(data['marginals'], names),
                         _correlations(data['correlations'], names), _limits(data['limits'], outputs), model_check)


# ---- construction ----
def fit_surrogate(parameters, outputs, marginals=None, correlations=(), limits=None, kernel=MATERN, trend=LINEAR,
                  noise=FITTED_NOISE, log=(), starts=5, seed=0, bounds=None, model_check=SCRIPT_STRICT,
                  first=None) -> Surrogate:
    """Surrogate of runs at parameters {name: values (n,)} with outputs {result: real values (n,), NaN = failed run},
    one independent regression per result. kernel 'matern52' | 'squared_exponential' (only for very smooth results),
    trend 'linear' | 'constant', noise 'fit' (solver noise estimated) | 'none' (the runs are reproduced), log: names of
    results > 0 whose logarithm is modelled (losses, quality factors), starts and seed: searches of the
    hyper-parameters.
    marginals {name: Marginal or (distribution, nominal, spread[, lower, upper])}, correlations [[name, name,
    coefficient]] and limits {result: (lower or None, upper or None)} are kept for yield_estimate and sensitivity.
    bounds {name: (lower, upper)}: the box scaled to [0, 1] (default: the range of the runs); first {result: (length
    scales, noise ratio)}: where the first search starts. ValueError for too few runs, a parameter or result that does
    not vary, complex values or curves; a Q^2 below 0.9 warns."""
    if not isinstance(parameters, dict) or not parameters or not isinstance(outputs, dict) or not outputs:
        raise ValueError('parameters and outputs must be non-empty dicts {name: values}')
    names = list(parameters)
    samples = np.column_stack([_column(parameters[name], f'parameter {name!r}') for name in names])
    if not np.all(np.isfinite(samples)):
        raise ValueError('every parameter value must be finite')
    values = {name: _column(column, f'result {name!r}') for name, column in outputs.items()}
    for name, column in values.items():
        if column.size != samples.shape[0]:
            raise ValueError(f'result {name!r} has {column.size} values, the parameters {samples.shape[0]}')
    log = (log,) if isinstance(log, str) else tuple(log)
    unknown = [name for name in log if name not in values]
    if unknown:
        raise ValueError(f"log: {', '.join(map(repr, unknown))} is no result ({', '.join(values)})")
    usable = np.any([np.isfinite(column) for column in values.values()], axis=0)
    if not usable.any():
        raise ValueError('no run has a usable result')
    scaling = (samples[usable].min(axis=0), samples[usable].max(axis=0)) if bounds is None else _bounds(bounds, names)
    fixed = [name for name, low, high in zip(names, *scaling) if not high > low]
    if fixed:
        raise ValueError(f"{', '.join(map(repr, fixed))} does not vary over the usable runs: leave it out")
    points = (samples - scaling[0]) / (scaling[1] - scaling[0])
    fitted, squares = {}, {}
    for name, column in values.items():
        used = np.isfinite(column)
        count = int(np.count_nonzero(used))
        if count > MAX_SAMPLES:
            model_check.refuse(f'surrogate of {name!r}: {count:,} runs (at most {MAX_SAMPLES:,}); so many need none, '
                               'or fit a part of them', f'the fit factorises a {count:,} x {count:,} matrix hundreds '
                               'of times: minutes to hours, and '
                               f'{8e-9 * (len(names) + 8) * count ** 2:.1f} GB of memory')

        def regress(used_points, modelled, name=name, key=used.tobytes()):
            if key not in squares:   # results usable in the same runs share the distances
                squares.clear()
                squares[key] = squared_differences(used_points)
            try:
                return fit_gaussian_process(used_points, modelled, kernel, trend, noise, starts, seed, squares[key],
                                            None if first is None else first.get(name))
            except ValueError as exc:
                raise ValueError(f'{name!r}: {exc}') from None
        if count == 0:
            raise ValueError(f'{name!r} has no usable run')
        fitted[name] = _Output(name, used, points, column, name in log, regress)
    surrogate = Surrogate(names, samples, values, fitted, scaling, _marginals(marginals, names),
                          _correlations(correlations, names), {} if limits is None else _limits(limits, values),
                          model_check)
    surrogate.report_quality()
    return surrogate


def surrogate_from_report(report, results=None, **options) -> Surrogate:
    """fit_surrogate of the runs of a parameter study: report = summary 'parameter_study' (Results.parameter_study()) or
    another record with its 'names' and 'table', results = derived values (None: all). The distributions, correlations
    and limits of the study are taken over unless options give others; the nominal run is used like the others."""
    table, names = report['table'], report['names']
    derived = table['derived']
    selected = list(derived) if results is None else [results] if isinstance(results, str) else list(results)
    unknown = [name for name in selected if name not in derived]
    if unknown:
        raise KeyError(f"no derived value {', '.join(map(repr, unknown))} in the study; it has: {', '.join(derived)}")
    completed = np.array([status == RUN_STATES[0] for status in table['status']], dtype=bool)
    outputs = {name: np.where(completed, _column(derived[name], f'result {name!r}'), math.nan) for name in selected}
    yields = (report.get('yield') or {}).get('results') or {}
    options.setdefault('limits', {name: (record['lower'], record['upper']) for name, record in yields.items()
                                  if name in selected})
    if 'marginals' not in options:
        options['marginals'] = {name: {'nominal': report['nominal'][name], **record}
                                for name, record in (report.get('distributions') or {}).items()}
    options.setdefault('correlations', report.get('correlations') or ())
    return fit_surrogate({name: table['parameters'][name] for name in names}, outputs, **options)


def goal_sign(goal) -> float:
    """1 for 'minimize', -1 for 'maximize'."""
    if goal not in ('minimize', 'maximize'):
        raise ValueError(f"goal must be 'minimize' or 'maximize', got {goal!r}")
    return 1.0 if goal == 'minimize' else -1.0


# ---- Sobol indices ----
def sobol_indices(function, marginals, samples=2 ** 14, seed=0) -> dict:
    """First-order and total variance shares of function(points (m, d)) -> (m,) for independent parameters marginals
    {name: Marginal}: {'parameters' {name: {'first', 'first_error', 'total', 'total_error'}}, 'variance', 'std',
    'samples'}. With two independent sample matrices A and B, A_i = A with column i of B, and f centred:
      first_i = mean(f(B) (f(A_i) - f(A))) / V  (Saltelli et al. 2010),
      total_i = mean((f(A) - f(A_i))^2) / (2 V)  (Jansen 1999),
    V the variance over A and B; samples (d + 2) evaluations. first: the share of the variance the parameter causes
    alone, total: with all its interactions; a small one can come out slightly negative. The errors (standard errors by
    bootstrap over the rows) are an upper estimate: the rows are a Latin hypercube."""
    names = list(marginals)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 100:
        raise ValueError(f'samples must be a whole number of at least 100, got {samples!r}')
    dimensions = len(names)
    scores = normal_scores('latin_hypercube', samples, np.eye(2 * dimensions), seed)
    first_matrix, second_matrix = (np.column_stack([marginals[name].values(scores[:, part + index])
                                                    for index, name in enumerate(names)])
                                   for part in (0, dimensions))
    first, second = np.asarray(function(first_matrix)), np.asarray(function(second_matrix))
    centre = 0.5 * (float(first.mean()) + float(second.mean()))
    first, second = first - centre, second - centre
    terms = np.empty((samples, 2 * dimensions + 2))   # row terms whose means give every index
    for index in range(dimensions):
        mixed = first_matrix.copy()
        mixed[:, index] = second_matrix[:, index]
        change = np.asarray(function(mixed)) - centre - first
        terms[:, index], terms[:, dimensions + index] = second * change, 0.5 * change ** 2
    terms[:, -2], terms[:, -1] = 0.5 * (first ** 2 + second ** 2), 0.5 * (first + second)

    def shares(means):
        variance = means[..., -2] - means[..., -1] ** 2
        return means[..., :-2] / variance[..., None], variance
    values, variance = shares(terms.mean(axis=0))
    if not variance > 1e-24 * max(centre ** 2, 1e-300):
        raise ValueError('the function does not vary over the distributions')
    counts = np.random.default_rng([seed, 1]).multinomial(samples, np.full(samples, 1.0 / samples), size=_BOOTSTRAPS)
    errors = shares(counts @ terms / samples)[0].std(axis=0, ddof=1)
    return {'parameters': {name: {'first': float(values[index]), 'first_error': float(errors[index]),
                                  'total': float(values[dimensions + index]),
                                  'total_error': float(errors[dimensions + index])}
                           for index, name in enumerate(names)},
            'variance': float(variance), 'std': math.sqrt(float(variance)), 'samples': samples}


# ---- helpers ----
def _yield_record(probability, inside) -> dict:
    """{'fraction', 'interval', 'model_interval'}: probability (points,), inside (draws, joint points) of
    yield_estimate."""
    fraction = float(probability.mean())
    drawn = fraction + inside.mean(axis=1) - float(probability[:inside.shape[1]].mean())
    tail = 50.0 * (1.0 - CONFIDENCE)
    model = [min(max(float(end), 0.0), 1.0) for end in np.percentile(drawn, [tail, 100.0 - tail])]
    model = [min(model[0], fraction), max(model[1], fraction)]
    sampled = wilson_interval(fraction * probability.size, probability.size)
    return {'fraction': fraction, 'model_interval': model,
            'interval': [max(0.0, fraction - math.hypot(fraction - model[0], fraction - sampled[0])),
                         min(1.0, fraction + math.hypot(model[1] - fraction, sampled[1] - fraction))]}


def _column(values, what) -> np.ndarray:
    """float64 (n,); ValueError for complex values and curves."""
    if np.iscomplexobj(np.asarray(values)):
        raise ValueError(f'{what} is complex: fit its real and imaginary part (smooth) or its magnitude as separate '
                         'real results, not a phase that wraps')
    column = np.asarray(values, dtype=np.float64)   # the text 'nan' of a JSON report included
    if column.ndim != 1:
        raise ValueError(f'{what} must be one number per run, got shape {column.shape}: of a curve or spectrum take '
                         'numbers that describe it (a peak position, a width, values at a few points)')
    return column


def _same_names(given, names, what) -> None:
    if set(given) != set(names):
        raise ValueError(f"{what} must give {', '.join(names)}, got {', '.join(map(str, given)) or 'none'}")


def _bounds(bounds, names) -> tuple:
    """(lower (d,), upper (d,)) of {name: (lower, upper)}."""
    if not isinstance(bounds, dict):
        raise ValueError('bounds must be a dict {parameter: (lower, upper)}')
    _same_names(bounds, names, 'bounds')
    ends = np.array([[float(end) for end in bounds[name]] for name in names], dtype=np.float64)
    if ends.shape != (len(names), 2) or not np.all(np.isfinite(ends)) or not np.all(ends[:, 0] < ends[:, 1]):
        raise ValueError('bounds: every parameter needs finite (lower, upper) with lower < upper')
    return ends[:, 0], ends[:, 1]


def _limits(limits, results) -> dict:
    """{result: (lower or None, upper or None)} checked."""
    checked = {}
    for name, pair in limits.items():
        if name not in results:
            raise ValueError(f"limit of {name!r}: no such result ({', '.join(results)})")
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or pair[0] is None and pair[1] is None:
            raise ValueError(f'limit of {name!r} must be (lower or None, upper or None), got {pair!r}')
        lower, upper = (None if end is None else float(end) for end in pair)
        if any(end is not None and not math.isfinite(end) for end in (lower, upper)) or (
                lower is not None and upper is not None and lower > upper):
            raise ValueError(f'limit of {name!r}: finite numbers with lower <= upper expected, got {pair!r}')
        checked[name] = (lower, upper)
    return checked


def _marginals(marginals, names) -> dict:
    """{name: Marginal} of Marginals, (distribution, nominal, spread[, lower, upper]) or dicts of these."""
    checked = {}
    for name, item in (marginals or {}).items():
        if name not in names:
            raise ValueError(f"distribution of {name!r}: no such parameter ({', '.join(names)})")
        if isinstance(item, dict):
            item = Marginal(item['distribution'], item['nominal'], item['spread'],
                            -math.inf if item.get('lower') is None else item['lower'],
                            math.inf if item.get('upper') is None else item['upper'])
        elif not isinstance(item, Marginal):
            item = Marginal(*item)
        if item.distribution not in DISTRIBUTIONS or not item.spread > 0.0 or (
                item.distribution == 'lognormal' and not item.nominal > 0.0) or not item.lower < item.upper:
            raise ValueError(f"distribution of {name!r}: one of {', '.join(DISTRIBUTIONS)} with a spread > 0 "
                             f'(lognormal: also a nominal value > 0), got {item!r}')
        checked[name] = item
    return checked


def _correlations(pairs, names) -> list:
    checked = []
    for first, second, coefficient in pairs:
        if first not in names or second not in names or first == second or not -1.0 <= coefficient <= 1.0:
            raise ValueError(f'correlation [{first!r}, {second!r}, {coefficient!r}]: two parameters and a coefficient '
                             'in [-1, 1] expected')
        checked.append([first, second, float(coefficient)])
    if checked and not is_semidefinite(correlation_matrix(names, checked)):
        raise ValueError('the correlations contradict each other: their matrix is not positive semidefinite')
    return checked


def _finite_or_none(value):
    return float(value) if math.isfinite(value) else None
