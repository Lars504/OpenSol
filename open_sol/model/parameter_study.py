"""Parameter study parts that need no model run (StudySpec.parameter_study): the resolved run list of random samples,
corners, grids and lists with its checks (shared by validate and model.study_sampling), and the report of the finished
runs: spread of every derived value, yield against the limits, linear sensitivity, and the plots the GUI and the run
directory draw."""
import itertools
import math
import re
from dataclasses import dataclass

import numpy as np

from .expressions import ExpressionError, error_message, evaluate_scalar
from .result_views import curve_xy
from .sampling import (CONFIDENCE, DISTRIBUTIONS, MAX_SIGMA, MIN_KEPT_PROBABILITY, SAMPLING_METHODS, Marginal,
                       correlation_matrix, is_semidefinite, linear_sensitivity, minimum_samples, normal_scores,
                       smallest_eigenvalue, summary_statistics, wilson_interval)
from .schema import OPTIMIZATION_STUDY
from .spec import CornerSpec, ResultLimitSpec, VariedParameterSpec
from .sweep_reuse import live_parameter_names

CORNERS, GRID, LIST = 'corners', 'grid', 'list'
PARAMETER_STUDY_METHODS = (*SAMPLING_METHODS, CORNERS, GRID, LIST)
RUN_STATES = ('completed', 'not_converged', 'failed')   # of a finished run; the last two are not used in statistics
MAX_RUNS = 100_000              # one table row and one set of numbers per run is kept in memory and summary.json
MAX_CORNER_PARAMETERS = 8       # corner_sigma: 2^8 = 256 runs; more is refused unless overridden
_WARNED_SIGN_CHANGES = 1e-3     # expected number of samples of the wrong sign from which a distribution is reported
_SIGMA_VALUE = re.compile(r'\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s+sigma\s*')
_HISTOGRAM_BINS = (5, 40)
_NAMED_RUNS = 4                 # runs outside the limits that the warning names
_MOST_LINES = 40                # lines of a grid plot; more combinations of the other parameters stay points
_LOG_RATIO = 100.0              # largest / smallest value from which an axis of positive values is logarithmic


def sigma_count(raw):
    """k of a 'k sigma' text ('-3 sigma'), None for anything else. No expression can read so (a blank is no operator),
    also with a parameter named sigma."""
    match = _SIGMA_VALUE.fullmatch(raw) if isinstance(raw, str) else None
    return None if match is None else float(match.group(1))


@dataclass
class ResolvedParameterStudy:
    """StudySpec.parameter_study evaluated over the base parameters: names, their nominal values {name: value}, one row
    of values (n_runs, n), a label and a kind ('nominal' | 'sample' | 'corner' | 'grid' | 'list') per run, the marginal
    distributions used {name: Marginal}, correlations [[name, name, coefficient]], limits {derived value: (lower or
    None, upper or None)}."""
    method: str
    names: list
    nominal: dict
    values: np.ndarray
    labels: list
    kinds: list
    marginals: dict
    correlations: list
    limits: dict
    seed: int | None

    @property
    def sampled(self) -> bool:
        return self.method in SAMPLING_METHODS

    def run_values(self, index) -> dict:
        """{parameter: value} of one run."""
        return {name: float(value) for name, value in zip(self.names, self.values[index])}


def planned_runs(spec) -> int:
    """Runs of StudySpec.parameter_study, 1 without one or while its settings give no count (validation says why)."""
    if spec.study.parameter_study is None:
        return 1
    try:
        return max(int(spec.study.parameter_study.run_count()), 1)
    except (TypeError, ValueError, AttributeError):
        return 1


def study_conflicts(spec) -> list:
    """Error texts of what a parameter study cannot run together with."""
    study, conflicts = spec.study, []
    if study.sweep is not None:   # every run does the sweep
        if study.parameter_study is not None and study.parameter_study.reuse_build is True:
            conflicts.append('reuse_build of the parameter study cannot be kept with a parameter sweep in every run: '
                             'switch it off and set reuse_build of the sweep, which then builds once per run')
        if isinstance(study.settings, dict) and study.settings.get('parity_sectors') is True:
            conflicts.append('a parameter sweep in every run is not available with parity_sectors: run one sector, or '
                             'make the swept parameter one of the parameter study')
    if study.estimation is not None:
        conflicts.append('a parameter estimation is set too; estimate first, then study the spread at the fitted '
                         'values: remove one of them')
    if study.adaptation is not None:
        conflicts.append('mesh refinement levels are set too; refine the mesh first, then study the spread on it: '
                         'clear adaptation or the parameter study')
    if study.type == OPTIMIZATION_STUDY:
        conflicts.append('every run would optimise a new design; keep the optimised design (its design file) and study '
                         'the tolerances with the analysis study')
    return conflicts


def resolve_parameter_study(spec, parameters) -> tuple:
    """(ResolvedParameterStudy or None, [error text], [warning text], [(refusal text, consequence)]) of
    spec.study.parameter_study over the base parameters {name: value}; None whenever an error is listed. Refusals can be
    overridden (core.model_check)."""
    return _Resolver(spec, parameters).resolve()


class _Resolver:
    def __init__(self, spec, parameters):
        self.spec, self.study, self.parameters = spec, spec.study.parameter_study, parameters
        self.errors, self.warnings, self.refusals = study_conflicts(spec), [], []
        self.nominal, self.items = {}, {}

    def resolve(self):
        study = self.study
        if study.method not in PARAMETER_STUDY_METHODS:
            self.errors.append(f"method {study.method!r} is not one of {', '.join(PARAMETER_STUDY_METHODS)}")
            return self._result(None)
        self._parameters()
        limits = self._limits()
        for name in ('nominal_run', 'reuse_build', 'keep_fields'):
            if not isinstance(getattr(study, name), bool):
                self.errors.append(f'{name} must be true or false, got {getattr(study, name)!r}')
        if self.spec.study.sweep is not None and not self.spec.study_values():
            self.errors.append("every run is a parameter sweep, and the table of the runs takes one number per run: add a "
                               "derived value with the source 'sweep' (e.g. operation rises_to, max or last over a "
                               'derived value of the points); for a table of every point make the swept parameter one '
                               "of the parameter study instead (method 'grid')")
        elif not self.spec.study_values():
            self.errors.append('add a derived value: the study reports their spread; of the other results only '
                               'the stored fields are kept of each run')
        if self.errors:
            return self._result(None)
        names = list(self.nominal)
        nominal_row = np.array([[self.nominal[name] for name in names]])
        marginals, correlations, seed = {}, [], None
        if study.method in SAMPLING_METHODS:
            marginals = {name: self._marginal(self.items[name]) for name in names}
            correlations = self._correlations(names)
            rows = [] if self.errors else self._samples(names, marginals, correlations)
            labels, kind, seed = [f'sample {index + 1}' for index in range(len(rows))], 'sample', study.seed
        elif study.method == CORNERS:
            rows, labels, marginals = self._corners(names)
            kind = 'corner'
        else:
            rows = self._grid(names) if study.method == GRID else self._list(names)
            kind = study.method
            labels = [f"{'point' if kind == GRID else 'set'} {index + 1}" for index in range(len(rows))]
        if self.errors:
            return self._result(None)
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, len(names))
        kinds = [kind] * len(rows)
        self._sign_changes(names, marginals, rows, kind == 'sample')
        if study.nominal_run and study.method not in (GRID, LIST):
            rows, labels, kinds = np.vstack([nominal_row, rows]), ['nominal', *labels], ['nominal', *kinds]
        return self._result(ResolvedParameterStudy(study.method, names, dict(self.nominal), rows, labels, kinds,
                                                   {name: item for name, item in marginals.items() if item is not None},
                                                   correlations, limits, seed))

    def _result(self, resolved):
        return (None if self.errors else resolved), self.errors, self.warnings, self.refusals

    def _number(self, raw, what):
        """float of a number / parameter expression; None after recording an error."""
        try:
            return evaluate_scalar(raw, self.parameters)
        except ExpressionError as exc:
            self.errors.append(f'{what}: {error_message(exc)}')
            return None

    def _parameters(self):
        """The varied parameters (self.items) and their values in the model (self.nominal); one that depends on another
        varied one is reported: its expression is replaced, as in a sweep."""
        items = self.study.parameters
        if not isinstance(items, list) or not items:
            self.errors.append('list at least one model parameter to vary under parameters')
            return
        known = {parameter.name for parameter in self.spec.parameters}
        for index, item in enumerate(items):
            if not isinstance(item, VariedParameterSpec):
                self.errors.append(f'parameter {index + 1} is not an object with name, distribution, spread, ...')
            elif item.name not in known:
                self.errors.append(f'parameter {index + 1}: {item.name!r} is not a model parameter; parameters: '
                                   f"{', '.join(sorted(known)) or 'none'}")
            elif item.name in self.items:
                self.errors.append(f"parameter '{item.name}' is listed twice")
            elif self.spec.study.sweep is not None and item.name == self.spec.study.sweep.parameter:
                self.errors.append(f"parameter '{item.name}' is also the parameter of the sweep in every run: vary it in "
                                   'one of them')
            elif item.name not in self.parameters:
                self.errors.append(f"parameter '{item.name}': its value in the model does not evaluate")
            else:
                self.items[item.name], self.nominal[item.name] = item, float(self.parameters[item.name])
        for name in self.items:
            sources = [other for other in self.items if other != name
                       and name in live_parameter_names(self.spec, other)]
            if sources:
                self.warnings.append(
                    f"parameter '{name}' is an expression of the varied {', '.join(map(repr, sources))}: each run "
                    f"replaces it by its own value, so it no longer follows. Vary {', '.join(map(repr, sources))} "
                    f"alone to keep the link, or give the deviation of '{name}' a parameter of its own")

    def _limits(self):
        limits = {}
        if not isinstance(self.study.limits, list):
            self.errors.append('limits must be a list of objects with result, lower, upper')
            return limits
        derived_names = [derived.name for derived in self.spec.study_values()]
        per_point = [] if self.spec.study.sweep is None else [derived.name for derived in self.spec.run_values()]
        for index, limit in enumerate(self.study.limits):
            if not isinstance(limit, ResultLimitSpec):
                self.errors.append(f'limit {index + 1} is not an object with result, lower, upper')
                continue
            where = f'limit of {limit.result!r}'
            if limit.result in per_point:
                self.errors.append(f"{where}: it has a value at every point of the sweep in a run; limit one number of "
                                   "the sweep: a derived value with the source 'sweep' (operation last: its last point)")
                continue
            if limit.result not in derived_names:
                self.errors.append(f"{where}: not a derived value; derived values: "
                                   f"{', '.join(derived_names) or 'none'}")
                continue
            if limit.result in limits:
                self.errors.append(f'{where}: listed twice')
                continue
            lower, upper = (None if raw is None else self._number(raw, f'{where}, {side}')
                            for raw, side in ((limit.lower, 'lower'), (limit.upper, 'upper')))
            if limit.lower is None and limit.upper is None:
                self.errors.append(f'{where}: give lower, upper or both')
            elif lower is not None and upper is not None and lower > upper:
                self.errors.append(f'{where}: lower {lower:g} is above upper {upper:g}')
            limits[limit.result] = (lower, upper)
        return limits

    # ---- distributions ----
    def _marginal(self, item):
        """Marginal of one varied parameter, None after recording an error."""
        where = f"parameter '{item.name}'"
        if item.distribution not in DISTRIBUTIONS:
            self.errors.append(f"{where}: distribution {item.distribution!r} is not one of {', '.join(DISTRIBUTIONS)}")
            return None
        if item.spread is None:
            meaning = 'half width' if item.distribution == 'uniform' else 'sigma'
            self.errors.append(f'{where}: give its spread ({meaning} of the {item.distribution} distribution)')
            return None
        nominal, spread = self.nominal[item.name], self._number(item.spread, f'{where}, spread')
        if spread is None:
            return None
        if not spread > 0.0:
            self.errors.append(f'{where}: spread must be > 0, got {spread:g}')
            return None
        if not isinstance(item.relative, bool):
            self.errors.append(f'{where}: relative must be true or false, got {item.relative!r}')
            return None
        if item.relative:
            if nominal == 0.0:
                self.errors.append(f'{where}: a relative spread needs a nominal value other than 0; give it absolute')
                return None
            spread *= abs(nominal)
        if item.distribution == 'lognormal' and not nominal > 0.0:
            self.errors.append(f'{where}: a lognormal distribution needs a nominal value > 0, got {nominal:g}')
            return None
        cut = item.distribution == 'truncated_normal'
        if not cut:
            if item.lower is not None or item.upper is not None:
                self.errors.append(f"{where}: lower / upper cut a 'truncated_normal' only, not {item.distribution!r}")
                return None
            return Marginal(item.distribution, nominal, spread)
        if item.lower is None and item.upper is None:
            self.errors.append(f"{where}: a truncated_normal needs lower, upper or both (else use 'normal')")
            return None
        bounds = []
        for raw, side, free in ((item.lower, 'lower', -math.inf), (item.upper, 'upper', math.inf)):
            count = sigma_count(raw)
            bounds.append(free if raw is None else nominal + count * spread if count is not None
                          else self._number(raw, f'{where}, {side}'))
        if None in bounds:
            return None
        if not bounds[0] < bounds[1]:
            self.errors.append(f'{where}: lower {bounds[0]:g} must be below upper {bounds[1]:g}')
            return None
        marginal = Marginal(item.distribution, nominal, spread, *bounds)
        if marginal.kept_probability() < MIN_KEPT_PROBABILITY:
            self.errors.append(f'{where}: lower / upper keep only {marginal.kept_probability():.2g} of the normal '
                               f'distribution around {nominal:g} (at least {MIN_KEPT_PROBABILITY:g})')
            return None
        return marginal

    def _sign_changes(self, names, marginals, rows, sampled):
        """Report distributions that give a value of the other sign than the nominal one."""
        for index, name in enumerate(names):
            marginal = marginals.get(name)
            if marginal is None or marginal.nominal == 0.0 or marginal.distribution not in ('normal', 'uniform'):
                continue
            changed = int(np.count_nonzero(rows[:, index] * marginal.nominal < 0.0))
            probability = marginal.sign_change_probability()
            if changed or (sampled and probability * len(rows) > _WARNED_SIGN_CHANGES):
                self.warnings.append(
                    f"parameter '{name}': its {marginal.distribution} distribution crosses 0 with probability "
                    f'{probability:.2g} per sample ({changed} of the {len(rows)} runs do). For a quantity that cannot '
                    f"be {'negative' if marginal.nominal > 0.0 else 'positive'} use truncated_normal or lognormal")

    # ---- samples ----
    def _whole_number(self, name, minimum):
        value = getattr(self.study, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            self.errors.append(f'{name} must be a whole number of at least {minimum}, got {value!r}')

    def _correlations(self, names):
        """[[name, name, coefficient]] of the listed pairs, a positive semidefinite set."""
        pairs, seen = [], set()
        if not isinstance(self.study.correlations, list):
            self.errors.append('correlations must be a list of [parameter, parameter, coefficient]')
            return pairs
        for index, raw in enumerate(self.study.correlations):
            where = f'correlation {index + 1}'
            if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                self.errors.append(f'{where} must be [parameter, parameter, coefficient], got {raw!r}')
                continue
            first, second, coefficient = raw
            unknown = [name for name in (first, second) if name not in names]
            if unknown:
                self.errors.append(f"{where}: {', '.join(map(repr, unknown))} is no varied parameter "
                                   f"({', '.join(names)})")
                continue
            if first == second or frozenset((first, second)) in seen:
                self.errors.append(f'{where}: {first!r} and {second!r} '
                                   + ('are one parameter' if first == second else 'are listed twice'))
                continue
            seen.add(frozenset((first, second)))
            value = self._number(coefficient, where)
            if value is not None and not -1.0 <= value <= 1.0:
                self.errors.append(f'{where}: the coefficient must lie in [-1, 1], got {value:g}')
            elif value is not None:
                pairs.append([first, second, value])
        if not self.errors:
            matrix = correlation_matrix(names, pairs)
            if not is_semidefinite(matrix):
                self.errors.append('the correlations contradict each other: their matrix is not positive semidefinite '
                                   f'(smallest eigenvalue {smallest_eigenvalue(matrix):.4g}); reduce a coefficient')
        return pairs

    def _samples(self, names, marginals, correlations):
        self._whole_number('seed', 0)
        self._whole_number('samples', minimum_samples(self.study.method, len(names), bool(correlations)))
        if not self.errors:
            self._bounded(self.study.samples)
        if self.errors:
            return []
        scores = normal_scores(self.study.method, self.study.samples, correlation_matrix(names, correlations),
                               self.study.seed)
        return np.column_stack([marginals[name].values(scores[:, index]) for index, name in enumerate(names)])

    # ---- corners, grids, lists ----
    def _bounded(self, count):
        if count > MAX_RUNS:
            self.errors.append(f'{count:,} runs are more than the {MAX_RUNS:,} a study can hold')
        return count <= MAX_RUNS

    def _corners(self, names):
        """(rows, labels, {name: Marginal or None}) of the named corners, then of every combination of +-corner_sigma
        (labels 'w- t+')."""
        study, rows, labels = self.study, [], []
        if not isinstance(study.corners, list):
            self.errors.append('corners must be a list of objects with name, values')
            return rows, labels, {}
        needs_spread = set(names) if study.corner_sigma is not None else set()
        for corner in study.corners:
            if isinstance(corner, CornerSpec) and isinstance(corner.values, dict):
                needs_spread.update(name for name, raw in corner.values.items()
                                    if name in names and sigma_count(raw) is not None)
        marginals = {name: self._marginal(self.items[name]) for name in names if name in needs_spread}
        if study.correlations:
            self.warnings.append('correlations apply to random samples only: the corners do not use them')
        for index, corner in enumerate(study.corners):
            row = self._corner_row(index, corner, names, marginals, labels)
            if row is not None:
                rows.append(row)
                labels.append(corner.name)
        if study.corner_sigma is not None:
            count = study.corner_sigma
            if isinstance(count, bool) or not isinstance(count, (int, float)) or not 0.0 < count <= MAX_SIGMA:
                self.errors.append(f'corner_sigma must be null or a number in (0, {MAX_SIGMA:g}], got {count!r}')
            if len(names) > MAX_CORNER_PARAMETERS:
                self.refusals.append((f'every combination of +-{count} sigma of {len(names)} parameters is '
                                      f'{2 ** len(names):,} runs (at most {MAX_CORNER_PARAMETERS} parameters)',
                                      'all of them run'))
            if not self.errors and self._bounded(2 ** len(names)):
                ends = [[(f'{name}{sign}', float(marginals[name].values(factor * count)))
                         for sign, factor in (('-', -1.0), ('+', 1.0))] for name in names]
                for combination in itertools.product(*ends):
                    labels.append(' '.join(label for label, _ in combination))
                    rows.append([value for _, value in combination])
        elif not study.corners:
            self.errors.append("add a corner (a name and its parameter values) or set corner_sigma (every combination "
                               'of +-k sigma)')
        return rows, labels, marginals

    def _corner_row(self, index, corner, names, marginals, taken):
        """Values of one named corner (parameters it does not name: nominal), None after recording an error."""
        if not isinstance(corner, CornerSpec) or not isinstance(corner.values, dict):
            self.errors.append(f'corner {index + 1} must be an object with a name and values {{parameter: value}}')
            return None
        where = f'corner {corner.name!r}'
        if not isinstance(corner.name, str) or not corner.name.strip() or corner.name in taken \
                or corner.name == 'nominal':
            self.errors.append(f"{where}: give every corner a name of its own ('nominal' is the nominal run)")
            return None
        row = dict(self.nominal)
        for name, raw in corner.values.items():
            if name not in names:
                self.errors.append(f"{where}: {name!r} is no varied parameter ({', '.join(names)}); add it under "
                                   'parameters')
                return None
            count = sigma_count(raw)
            if count is None:
                row[name] = self._number(raw, f'{where}, {name}')
            elif abs(count) > MAX_SIGMA:
                self.errors.append(f'{where}: {name} = {raw}: at most +-{MAX_SIGMA:g} sigma')
                return None
            else:
                row[name] = None if marginals[name] is None else float(marginals[name].values(count))
        return None if None in row.values() else [row[name] for name in names]

    def _value_columns(self, names):
        columns = []
        for name in names:
            values = self.items[name].values
            if not isinstance(values, list) or not values:
                self.errors.append(f"parameter '{name}': method {self.study.method!r} needs a list of values")
                continue
            columns.append([self._number(raw, f"parameter '{name}', value {index + 1}")
                            for index, raw in enumerate(values)])
        return columns

    def _grid(self, names):
        """Every combination, the last parameter fastest: runs that share the values of the first ones follow each other
        (geometry parameters first: their element mesh is then reused)."""
        columns = self._value_columns(names)
        if self.errors or not self._bounded(math.prod(len(column) for column in columns)):
            return []
        return list(itertools.product(*columns))

    def _list(self, names):
        columns = self._value_columns(names)
        lengths = {name: len(column) for name, column in zip(names, columns)}
        if not self.errors and len(set(lengths.values())) > 1:
            self.errors.append("method 'list' runs one row of values at a time: every parameter needs the same number "
                               f"of values, got {', '.join(f'{name} {count}' for name, count in lengths.items())}")
        if self.errors or not self._bounded(len(columns[0])):
            return []
        return list(zip(*columns))


def checked_runs(resolved, at_most=16) -> list:
    """Indices of the runs whose models validation looks at: every run of a short study, else per parameter the runs of
    its smallest and largest value."""
    indices = [index for index, kind in enumerate(resolved.kinds) if kind != 'nominal']
    if len(indices) <= at_most:
        return indices
    rows = resolved.values[indices]
    ends = [*np.argmin(rows, axis=0), *np.argmax(rows, axis=0)]
    return sorted({indices[int(position)] for position in ends})


# ---- report ----
def result_verdicts(values, limits, usable) -> np.ndarray:
    """Per run 1 within the limits, 0 outside, -1 not known (the run is not usable or its value not finite)."""
    lower, upper = limits
    values = np.asarray(values, dtype=np.float64)
    known = np.asarray(usable, dtype=bool) & np.isfinite(values)
    lower, upper = -math.inf if lower is None else lower, math.inf if upper is None else upper
    with np.errstate(invalid='ignore'):
        within = (values >= lower) & (values <= upper)
    return np.where(known, within.astype(np.int64), -1)


def yield_record(verdicts, sampled) -> dict:
    """{'passed', 'runs', 'fraction', 'interval', 'computed'} of result_verdicts: fraction counts the unknown runs as
    outside the limits (a run that failed is no working device), computed {'runs', 'fraction', 'interval'} leaves them
    out (it may have failed for a numerical reason); interval = Wilson interval of a random sample, else None."""
    def share(passed, runs):
        return {'runs': runs, 'fraction': passed / runs if runs else None,
                'interval': wilson_interval(passed, runs) if sampled and runs else None}
    passed = int(np.count_nonzero(verdicts == 1))
    return {'passed': passed, **share(passed, int(verdicts.size)),
            'computed': share(passed, int(np.count_nonzero(verdicts >= 0)))}


def study_report(resolved, table, partial) -> dict:
    """{'statistics', 'yield', 'sensitivity', 'counts'} of the finished runs (table: 'kind', 'status', 'parameters'
    {name: [value]}, 'derived' {name: [value]} per run) and the table's 'within_limits' column [true | false | null per
    run]. The nominal run is in no statistic. Runs that failed or did not converge enter no statistic and count as
    outside the limits (yield_record)."""
    status = np.asarray(table['status'], dtype=object)
    counted = np.array([kind != 'nominal' for kind in table['kind']], dtype=bool)
    usable = status == 'completed'
    samples = np.column_stack([np.asarray(table['parameters'][name], dtype=np.float64) for name in resolved.names])
    statistics, sensitivity, yields = {}, {}, {}
    joint = np.ones(len(status), dtype=np.int64)   # -1 while a verdict is unknown and none is 'outside'
    for name, column in table['derived'].items():
        values = np.asarray(column, dtype=np.float64)
        used = counted & usable & np.isfinite(values)
        statistics[name] = summary_statistics(values[used], resolved.sampled)
        statistics[name]['left_out'] = int(np.count_nonzero(counted)) - int(np.count_nonzero(used))
        if resolved.sampled:
            sensitivity[name] = linear_sensitivity(samples[used], values[used], resolved.names)
        if name in resolved.limits:
            verdicts = result_verdicts(values, resolved.limits[name], usable)
            lower, upper = resolved.limits[name]
            yields[name] = {'lower': lower, 'upper': upper, **yield_record(verdicts[counted], resolved.sampled)}
            joint = np.where((joint == 0) | (verdicts == 0), 0, np.minimum(joint, verdicts))
    table['within_limits'] = [None if not resolved.limits or value < 0 else bool(value) for value in joint]
    return {'partial': bool(partial), 'counts': {'runs': int(np.count_nonzero(counted)),
                                                 **{state: int(np.count_nonzero(counted & (status == state)))
                                                    for state in RUN_STATES}},
            'statistics': statistics, 'sensitivity': sensitivity if resolved.sampled else None,
            'yield': None if not resolved.limits else {
                'confidence': CONFIDENCE, 'interval_method': 'wilson' if resolved.sampled else None,
                'results': yields, 'all': yield_record(joint[counted], resolved.sampled)}}


def report_message(report) -> str:
    """'97 of 100 runs used (2 failed, 1 not converged); within all limits 88 % (80 % .. 93 %)' of a summary
    'parameter_study'."""
    counts = report['counts']
    left_out = [f"{counts[state]} {text}" for state, text in (('failed', 'failed'), ('not_converged', 'not converged'))
                if counts[state]]
    text = f"{counts['completed']} of {counts['runs']} runs used" + (f" ({', '.join(left_out)})" if left_out else '')
    if report['partial']:
        text = f"stopped after {counts['runs']} of {report['planned_runs']} planned runs: {text}"
    if report['yield'] is None:
        return text
    record = report['yield']['all']
    text += f'; within all limits: {yield_text(record)}'
    if record['computed']['runs'] != record['runs']:
        text += f" (of the runs that were computed: {yield_text(record['computed'])})"
    return text


def missed_limits_text(report) -> str:
    """'2 of 9 runs miss a limit: L = 1e-07 (V_th = 0.52); ...' of a study of chosen sets (corners, grid, list), '' for
    random samples (the yield says it) and without a miss."""
    if report['yield'] is None or report['seed'] is not None:
        return ''
    table = report['table']
    missed = [index for index, within in enumerate(table['within_limits']) if within is False]
    if not missed:
        return ''

    def outside(index):
        values = {name: table['derived'][name][index] for name in report['yield']['results']}
        return ', '.join(f'{name} = {value:.6g}' for name, value in values.items()
                         if result_verdicts([value], (report['yield']['results'][name]['lower'],
                                                      report['yield']['results'][name]['upper']), [True])[0] == 0)
    named = [f'{run_label(report, index)}: {outside(index)}' for index in missed[:_NAMED_RUNS]]
    more = len(missed) - len(named)
    return (f"{len(missed)} of {len(table['status'])} runs {'misses' if len(missed) == 1 else 'miss'} a limit: "
            + '; '.join(named) + (f'; and {more} more' if more else ''))


def yield_text(record) -> str:
    """'88 % (80 % .. 93 %)' of a yield_record or its 'computed' part, 'none' without a run."""
    if record['fraction'] is None:
        return 'none'
    text = f"{100.0 * record['fraction']:.4g} %"
    if record['interval'] is not None:
        text += ' ({:.4g} % .. {:.4g} %)'.format(*(100.0 * end for end in record['interval']))
    return text


# ---- table and plots of a report ----
def run_label(report, index) -> str:
    """'hot corner (T = 400, h = 5)' of a run of a parameter study report; of a run that the study names by a number
    only its values."""
    table = report['table']
    if index is None or index >= len(table['label']):
        return 'a run that was stopped'
    values = ', '.join(f'{name} = {column[index]:.6g}' for name, column in table['parameters'].items())
    if table['kind'][index] in ('corner', 'nominal', 'sample'):
        return f"{table['label'][index]} ({values})"
    return values


def table_rows(report) -> tuple:
    """(column names, rows) of every run: label, kind, status, the parameters, the derived values, within_limits,
    message."""
    table = report['table']
    parameters, derived = table['parameters'], table['derived']
    columns = ['label', 'kind', 'status', *parameters, *derived, 'within_limits', 'message']
    rows = [[*heads, *(parameters[name][index] for name in parameters), *(derived[name][index] for name in derived),
             table['within_limits'][index], table['message'][index]]
            for index, heads in enumerate(zip(table['label'], table['kind'], table['status']))]
    return columns, rows


def _used_values(report, result):
    """(mask of the counted, completed runs with a finite value, values) of a derived value."""
    table = report['table']
    values = np.asarray(table['derived'][result], dtype=np.float64)
    used = np.array([kind != 'nominal' and status == 'completed'
                     for kind, status in zip(table['kind'], table['status'])], dtype=bool)
    return used & np.isfinite(values), values


def _limit_values(report, result) -> list:
    record = ((report.get('yield') or {}).get('results') or {}).get(result) or {}
    return [(f'{side} limit', record[side]) for side in ('lower', 'upper') if record.get(side) is not None]


def histogram_xy(report, result, unit=''):
    """'xy' result of the histogram of a derived value in `unit` (its outline, then the limits as vertical lines); None below 2
    values or without a spread."""
    used, values = _used_values(report, result)
    values = values[used]
    if values.size < 2 or not float(values.max()) > float(values.min()):
        return None
    bins = min(_HISTOGRAM_BINS[1], max(_HISTOGRAM_BINS[0], math.ceil(math.sqrt(values.size))))
    edges = np.linspace(float(values.min()), float(values.max()), bins + 1)
    if not np.all(np.diff(edges) > 0.0):   # a spread at the last digits
        return None
    counts = np.histogram(values, bins=edges)[0]
    curves = [('runs', np.repeat(edges, 2), np.concatenate([[0], np.repeat(counts, 2), [0]]), '')]
    curves += [(name, [value, value], [0, int(counts.max())], '') for name, value in _limit_values(report, result)]
    return curve_xy(curves, result, unit, 'number of runs')


def scatter_xy(report, result, parameter, unit=''):
    """'xy' result of a derived value in `unit` against one parameter, one point per used run (and the limits as horizontal
    lines); None without a point. A grid: a line ('connected') per combination of the other parameters."""
    used, values = _used_values(report, result)
    if not used.any():
        return None
    if report['method'] == GRID:
        lines = _grid_lines(report, parameter, np.where(used, values, math.nan), unit)
        if lines:
            x = np.concatenate([line[1] for line in lines])
            limits = _limit_values(report, result)
            ends = [float(x.min()), float(x.max())]
            axes = {'log_x': log_axis(x), 'log_y': log_axis(np.concatenate([line[2] for line in lines] + [
                [value for _name, value in limits]]))}
            lines += [(name, ends, [value, value], unit) for name, value in limits]
            return curve_xy(lines, parameter, '', result, connected=True, **axes)
    x = np.asarray(report['table']['parameters'][parameter], dtype=np.float64)[used]
    ends = [float(x.min()), float(x.max())]
    curves = [('runs', x, values[used], unit)]
    curves += [(name, ends, [value, value], unit) for name, value in _limit_values(report, result)]
    return curve_xy(curves, parameter, '', result)


def grid_plots(report, units=None) -> list:
    """[(derived value, parameter, scatter_xy)] of a grid, [] of any other study."""
    if report['method'] != GRID:
        return []
    limited = (report['yield'] or {}).get('results') or {}
    names = sorted(report['statistics'], key=lambda name: name not in limited)      # those with limits first
    plots = [(name, parameter, scatter_xy(report, name, parameter, (units or {}).get(name, '')))
             for name in names for parameter in report['names']]
    return [plot for plot in plots if plot[-1] is not None]


def _grid_lines(report, parameter, values, unit) -> list:
    """[(text of the other parameters, x, values, unit)] of a grid, a run without a usable value as a gap; [] for more
    than _MOST_LINES."""
    parameters = report['table']['parameters']
    others = [name for name in parameters if name != parameter]
    rows = {}
    for index, key in enumerate(zip(*(parameters[name] for name in others)) if others else [()] * values.size):
        rows.setdefault(key, []).append(index)
    if len(rows) > _MOST_LINES:
        return []
    texts = [', '.join(f'{name} = {value:.6g}' for name, value in zip(others, key)) for key in rows]
    if len(set(texts)) < len(texts):
        texts = [', '.join(f'{name} = {value!r}' for name, value in zip(others, key)) for key in rows]
    x = np.asarray(parameters[parameter], dtype=np.float64)
    return [(text or 'runs', x[row], values[row], unit) for text, row in zip(texts, rows.values())]


def log_axis(values) -> bool:
    """Whether an axis over these values (nan: none) is better logarithmic: all positive, over about two decades."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return bool(values.size) and float(values.min()) > 0.0 and float(values.max() / values.min()) > _LOG_RATIO
