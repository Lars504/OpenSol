"""Minimum or maximum of an expensive result over a few parameters in few runs (Bayesian optimisation): SurrogateSearch
proposes the runs by the expected improvement of a surrogate (model.surrogate_study), its caller runs them."""
import math

import numpy as np

from ..core.model_check import reported_elsewhere
from .sampling import normal_cdf, normal_scores
from .surrogate import (CONSTANT, KERNELS, MATERN, interval_probability, log_expected_improvement, maximise,
                        minimum_samples)
from .surrogate_study import _bounds, _limits, fit_surrogate, goal_sign

_LEAST_PROBABILITY = 1e-300   # of meeting a limit: keeps its logarithm finite
_MISS = 1e-2                  # by which a failed run misses a limit, in standard deviations of the runs
_QUIET_PROPOSALS = 2          # proposals in a row with an expected gain below the tolerance that end the search
_SEARCH_STARTS = 3            # likelihood searches per fit: the last hyper-parameters and two random points


class SurrogateSearch:
    """Ask and tell: rows = ask(count), run the model there, tell(rows, {result: values}), until finished or the runs
    are used up; best().

    The first `initial` runs are a Latin hypercube of the box bounds {parameter: (lower, upper)}. Then each proposal
    maximises log EI + sum log P(limit met): EI = E[max(best - f, 0)] of the surrogate (of -f when maximising), best
    the lowest predicted mean over the runs that met the limits {result: (lower or None, upper or None)}; while no run
    met them only the probabilities count. Within one ask(count) every proposal enters the surrogate (and best) with
    its predicted mean as value, so the next one looks elsewhere. A failed run (NaN) enters the proposals, not the
    reported fit, as max(prediction + deviation, best), or as one that misses the first limit while no run met them:
    its closest neighbourhood promises nothing, and nothing else is learned from it.
    finished: the expected gain (times the probability of meeting the limits) of 2 asks in a row was below tolerance x
    the spread of the runs. No proof of a global optimum: a dip narrower than the distance between the runs goes unseen.
    log: names of results > 0 whose logarithm is modelled (the gain is then one of the logarithm)."""

    def __init__(self, bounds, result, goal='minimize', limits=None, initial=None, tolerance=1e-3, kernel=MATERN,
                 log=(), seed=0):
        if not isinstance(bounds, dict) or not bounds:
            raise ValueError('bounds must be a non-empty dict {parameter: (lower, upper)}')
        self.names = list(bounds)
        self.lower, self.upper = _bounds(bounds, self.names)
        self.result, self.goal, self.sign = result, goal, goal_sign(goal)
        limits = {} if limits is None else dict(limits)
        self.limits = _limits(limits, limits)
        self.results = [result, *(name for name in self.limits if name != result)]
        if kernel not in KERNELS:
            raise ValueError(f"unknown kernel {kernel!r}; valid: {', '.join(KERNELS)}")
        self.log = (log,) if isinstance(log, str) else tuple(log)
        unknown = [name for name in self.log if name not in self.results]
        if unknown:
            raise ValueError(f"log: {', '.join(map(repr, unknown))} is neither the result nor limited")
        fewest = minimum_samples(len(self.names), CONSTANT)
        initial = max(4 * len(self.names), fewest + 2) if initial is None else initial
        if isinstance(initial, bool) or not isinstance(initial, int) or initial < fewest:
            raise ValueError(f'initial must be a whole number of at least {fewest} runs for {len(self.names)} '
                             f'parameters, got {initial!r}')
        if not 0.0 <= tolerance < 1.0:
            raise ValueError(f'tolerance must lie in [0, 1), got {tolerance!r}')
        self.initial, self.tolerance, self.kernel, self.seed = initial, float(tolerance), kernel, seed
        self._design = normal_cdf(normal_scores('latin_hypercube', initial, np.eye(len(self.names)), seed))
        self._generator = np.random.default_rng([seed, 1])
        self.samples = np.empty((0, len(self.names)))
        self.values = {name: np.empty(0) for name in self.results}
        self.expected_gain = None   # share of the spread the last ask expected to gain; None: not known
        self._quiet, self._hyperparameters = 0, None

    @property
    def finished(self) -> bool:
        return self._quiet >= _QUIET_PROPOSALS

    # ---- runs ----
    def tell(self, rows, outputs) -> None:
        """Add runs at rows (m, d) with outputs {result: values (m,)} (the result and every limited one; NaN = failed).
        Runs from elsewhere count too: inside the box, they replace initial runs."""
        rows = np.atleast_2d(np.asarray(rows, dtype=np.float64))
        if rows.shape[1] != len(self.names) or not np.all(np.isfinite(rows)):
            raise ValueError(f'rows must be finite with one column per parameter ({", ".join(self.names)})')
        slack = 1e-9 * (self.upper - self.lower)
        if np.any((rows < self.lower - slack) | (rows > self.upper + slack)):
            raise ValueError('a run lies outside the bounds of the search')
        columns = {name: np.asarray(outputs[name], dtype=np.float64) for name in self.results}
        if any(column.shape != (rows.shape[0],) for column in columns.values()):
            raise ValueError(f'every result needs {rows.shape[0]} values, one per row')
        self.samples = np.vstack([self.samples, rows])
        self.values = {name: np.concatenate([self.values[name], columns[name]]) for name in self.results}

    def usable(self) -> np.ndarray:
        """Per run whether every result is finite."""
        return np.all([np.isfinite(column) for column in self.values.values()], axis=0)

    def feasible(self) -> np.ndarray:
        """Per run whether it is usable and meets every limit."""
        met = self.usable()
        for name, (lower, upper) in self.limits.items():
            with np.errstate(invalid='ignore'):
                met &= (self.values[name] >= (-math.inf if lower is None else lower)) & (
                    self.values[name] <= (math.inf if upper is None else upper))
        return met

    def best(self):
        """{'run' (0-based, in the order told), 'parameters' {name: value}, 'values' {result: value}} of the best run
        within the limits, None without one. A computed run, no prediction."""
        met = np.flatnonzero(self.feasible())
        if not met.size:
            return None
        run = int(met[np.argmin(self.sign * self.values[self.result][met])])
        return {'run': run, 'parameters': {name: float(value) for name, value in zip(self.names, self.samples[run])},
                'values': {name: float(column[run]) for name, column in self.values.items()}}

    def surrogate(self, **options):
        """model.surrogate_study.Surrogate of the usable runs so far (options: fit_surrogate)."""
        usable = self.usable()
        return fit_surrogate(
            {name: self.samples[:, index] for index, name in enumerate(self.names)},
            {name: np.where(usable, column, math.nan) for name, column in self.values.items()},
            **{'limits': self.limits, 'kernel': self.kernel, 'trend': CONSTANT, 'log': self.log, 'seed': self.seed,
               'bounds': dict(zip(self.names, zip(self.lower, self.upper))), **options})

    # ---- proposals ----
    def ask(self, count=1) -> np.ndarray:
        """(m, d) parameter values to run next, tell() them before the next ask: the rest of the initial design (at most
        count rows), else count proposals; random points while too many runs failed for a fit."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f'count must be a whole number of at least 1, got {count!r}')
        done = self.samples.shape[0]
        if done < self.initial:
            unit = self._design[done:done + count]
        elif int(np.count_nonzero(self.usable())) < minimum_samples(len(self.names), CONSTANT):
            unit = self._generator.random((count, len(self.names)))
        else:
            unit = self._proposals(count)
        return self.lower + unit * (self.upper - self.lower)

    def _proposals(self, count):
        surrogate = self.surrogate(starts=_SEARCH_STARTS, first=self._hyperparameters,
                                   model_check=reported_elsewhere())
        self._hyperparameters = {name: (output.process.length_scales, output.process.noise_ratio)
                                 for name, output in surrogate.outputs.items()}
        processes = {name: output.process for name, output in surrogate.outputs.items()}
        limits = {name: surrogate.outputs[name].limits(pair) for name, pair in self.limits.items()}
        met = self.feasible()
        order = np.argsort(self.sign * np.where(self.usable(), self.values[self.result], math.nan))   # NaN last
        ranked = [run for run in order if met[run]][:10] or list(order[:10])
        points = surrogate.scaled(self.samples)
        best = (float(np.min(self.sign * processes[self.result].mean(points[met]))) if met.any() else None)
        failed = points[~self.usable()]
        if len(failed):   # without this the same failing point could be proposed for ever
            name = self.result if best is not None else next(iter(limits))
            mean, std = processes[name].predict(failed)
            if best is not None:
                lie = self.sign * np.maximum(self.sign * mean + std, best)
            else:
                low, high = limits[name]
                lie = (np.minimum(mean, low - std - _MISS) if math.isfinite(low)
                       else np.maximum(mean, high + std + _MISS))
            processes[name] = processes[name].extended(failed, lie)
        rows = []
        for proposal in range(count):
            point, value = maximise(
                lambda candidates: self._score(candidates, processes, limits, best), len(self.names),
                self._seeds(points[ranked]), self._generator)
            if proposal == 0:
                self._judge(value if best is not None else None, surrogate.outputs[self.result].process.values)
            rows.append(point)
            if proposal < count - 1:
                believed = {name: process.mean(point[None, :]) for name, process in processes.items()}
                processes = {name: process.extended(point[None, :], believed[name])
                             for name, process in processes.items()}
                if best is not None and all(low <= believed[name][0] <= high for name, (low, high) in limits.items()):
                    best = min(best, float(self.sign * believed[self.result][0]))
        return np.array(rows)

    def _score(self, points, processes, limits, best):
        """log EI + sum log P(limit met), without the first term while best is None."""
        score = np.zeros(points.shape[0])
        if best is not None:
            mean, std = processes[self.result].predict(points)
            score += log_expected_improvement(self.sign * mean, std, best)
        for name, (lower, upper) in limits.items():
            probability = interval_probability(*processes[name].predict(points), lower, upper)
            score += np.log(np.maximum(probability, _LEAST_PROBABILITY))
        return score

    def _seeds(self, points):
        """The best runs and points around them at three distances: the acquisition is narrow there."""
        around = [points[0] + scale * self._generator.standard_normal((4, len(self.names)))
                  for scale in (0.1, 0.01, 0.001)]
        return np.vstack([*around, points])

    def _judge(self, log_gain, values):
        """Keep the expected gain as a share of the spread of the runs and count the quiet proposals."""
        if log_gain is None:
            self.expected_gain, self._quiet = None, 0
            return
        self.expected_gain = math.exp(log_gain) / float(np.ptp(values))
        self._quiet = self._quiet + 1 if self.expected_gain < self.tolerance else 0
