"""Surrogate models from a script: fit_surrogate (numbers of any runs; Results.surrogate: those of a parameter study),
save_surrogate / load_surrogate (JSON), and optimize_parameters: the best parameters of a model in few runs, proposed by
a surrogate (Bayesian optimisation), each a parameter study of method 'list'. optimize_function: the same search over
any Python function, for example one that runs several models; SurrogateSearch: its proposals alone."""
import math
from pathlib import Path

from ..core.model_check import SCRIPT_STRICT
from ..io.results_io import read_json, write_json
from ..model.parameter_study import LIST, RUN_STATES
from ..model.schema import short_repr
from ..model.spec import ParameterStudySpec, VariedParameterSpec
from ..model.surrogate import MATERN
from ..model.surrogate_search import SurrogateSearch
from ..model.surrogate_study import Surrogate, fit_surrogate   # noqa: F401 (re-exported by the facade)
from .common import _as_spec
from .run_pipeline import RunError, run

SEARCH_FILE, SURROGATE_FILE = 'search.json', 'surrogate.json'
_COMPLETED, _FAILED = RUN_STATES[0], RUN_STATES[2]


def save_surrogate(surrogate, path) -> Path:
    """Write a Surrogate as JSON (its runs and hyper-parameters); returns the Path."""
    path = Path(path)
    write_json(path, surrogate.to_dict())
    return path


def load_surrogate(path, model_check=SCRIPT_STRICT) -> Surrogate:
    """Surrogate of a save_surrogate file, nothing fitted again; ValueError for a file that is none."""
    return Surrogate.from_dict(read_json(path), model_check)


def optimize_parameters(spec, bounds, result, out_dir, goal='minimize', limits=None, evaluations=40, initial=None,
                        batch=1, tolerance=1e-3, kernel=MATERN, log=(), start=None, seed=0, reuse_build=False,
                        backend=None, progress=None, jobs=None) -> dict:
    """Lowest or highest ('maximize') derived value `result` of a model over bounds {parameter: (lower, upper)} in at
    most `evaluations` runs, the derived values of limits {name: (lower or None, upper or None)} kept inside them:
    model.surrogate_search.SurrogateSearch proposes, run() computes (blocking, on this thread; the GPU rules of run).

    initial: runs of the first, space-filling design (default 4 per parameter, at least 2 more than a fit needs); then
    batch runs per proposal step (1 is best where the runs follow each other). jobs as for run: the runs of the first
    design and of a batch beside each other on the cpu. It ends early when two steps in a row
    expect a gain below tolerance x the spread of the runs. log: results > 0 whose logarithm is modelled. start: a
    parameter study report (Results.parameter_study()) or an earlier record (search.json, its path or dict) of the same
    model whose runs inside bounds count as done and are not repeated; they are no part of `evaluations`. A failed run
    is listed and avoided. The study settings of the model stay, its sweep, estimation, refinement levels and parameter
    study are left out; only where result and limits are derived values across the sweep (source 'sweep') every run does
    the sweep.

    out_dir/step_<k>: run directories (no arrays); out_dir/search.json, rewritten after every step: the returned record
    {'goal', 'result', 'limits', 'bounds', 'names', 'table' (as a parameter study's: label, kind 'start' | 'initial' |
    'proposal', status, message, parameters {name: [..]}, derived {name: [..]}), 'evaluations', 'best' null or {'run'
    (row of the table), 'parameters', 'values'}, 'expected_gain' (share of the spread; null: not known), 'converged',
    'stop_reason' ('converged' | 'max_evaluations' | 'running'), 'surrogate_file' (null when too few runs worked)};
    model.surrogate_study.surrogate_from_report takes it too. out_dir/surrogate.json: the final surrogate.
    ValueError before any run for bad arguments, RunError when no run of the first step could be computed."""
    spec, out_dir = _as_spec(spec), Path(out_dir)
    known = [parameter.name for parameter in spec.parameters]
    search = SurrogateSearch(bounds, result, goal, limits, initial, tolerance, kernel, log, seed)
    across = [derived.name for derived in spec.across_values()]
    swept = any(name in across for name in search.results)   # every run does the sweep of the model
    derived_names = across if swept else [derived.name for derived in spec.run_values()]
    if swept and spec.study.sweep is None:
        raise ValueError(f"{', '.join(name for name in search.results if name in across)}: a value across a parameter "
                         'sweep, and the model has none')
    if swept and reuse_build:
        raise ValueError('reuse_build is not available for values across a sweep: set reuse_build of the sweep in the '
                         'model, which then builds once per run')
    for name in search.results:
        if swept and name not in across and name in [derived.name for derived in spec.run_values()]:
            raise ValueError(f"{name!r} has a value at every point of the sweep, and {', '.join(across)} one of the whole "
                             "sweep: take a derived value with the source 'sweep' (operation last: its last point)")
        if name not in derived_names:
            raise ValueError(f"{name!r} is no derived value of the model; it has: {', '.join(derived_names) or 'none'}")
    for name in search.names:
        if name not in known:
            raise ValueError(f"{name!r} is no parameter of the model; it has: {', '.join(known) or 'none'}")
    spec.study.estimation = spec.study.adaptation = None
    if not swept:
        spec.study.sweep = None
    return _optimize(search, lambda rows, step: _run_rows(spec, search.names, rows, derived_names,
                                                          out_dir / f'step_{step:03d}', reuse_build, backend, progress,
                                                          jobs),
                     derived_names, evaluations, None, batch, start, out_dir)


def optimize_function(function, bounds, out_dir, result='objective', goal='minimize', limits=None, evaluations=40,
                      initial=None, batch=1, tolerance=1e-3, kernel=MATERN, log=(), start=None, seed=0) -> dict:
    """optimize_parameters for any Python function: the lowest or highest `result` over bounds {parameter: (lower,
    upper)}, for a figure of merit that one model does not give (several models, other programs, a formula of results).

    function(parameters {name: float}) returns {name: number} with at least `result` and every limited name (others are
    kept in the table), or one number: the result. It is called one point at a time on this thread. An exception or a
    value that is not finite makes that point a failed run: listed with its message and avoided from then on. A dict
    without a name that is needed is a ValueError. After every call out_dir/search.json has the record of
    optimize_parameters (its table, best, stop_reason; with the same arguments start=<that file> goes on where a search
    was interrupted); out_dir/surrogate.json: the final surrogate. goal, limits, evaluations, initial, batch, tolerance,
    kernel, log, start: see optimize_parameters. RunError when every point of the first design failed."""
    if not callable(function):
        raise ValueError(f'function must be callable with a dict of parameters, got {function!r}')
    search = SurrogateSearch(bounds, result, goal, limits, initial, tolerance, kernel, log, seed)
    return _optimize(search, lambda rows, step: [_call(function, search, row) for row in rows], None, evaluations, 1,
                     batch, start, Path(out_dir))


# ---- helpers ----
def _optimize(search, evaluate, known, evaluations, design_batch, batch, start, out_dir) -> dict:
    """The loop of optimize_parameters / optimize_function: ask, outcomes = evaluate(rows, step) as [(status, message,
    {derived: number})], tell, write the record. known: the derived names of the table (None: those the runs return);
    design_batch: rows per step of the initial design (None: all of it)."""
    for name, count in (('evaluations', evaluations), ('batch', batch)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f'{name} must be a whole number of at least 1, got {count!r}')
    table = {'label': [], 'kind': [], 'status': [], 'message': [], 'parameters': {name: [] for name in search.names},
             'derived': {name: [] for name in (search.results if known is None else known)}}
    record = {'goal': search.goal, 'result': search.result,
              'limits': {name: list(pair) for name, pair in search.limits.items()},
              'bounds': {name: [float(low), float(high)] for name, low, high in
                         zip(search.names, search.lower, search.upper)},
              'names': list(search.names), 'table': table, 'evaluations': 0, 'best': None, 'expected_gain': None,
              'converged': False, 'stop_reason': 'running', 'surrogate_file': None}
    if start is not None:
        _take_over(search, table, start, known)
    step = 0
    while record['evaluations'] < evaluations:
        done, room = search.samples.shape[0], evaluations - record['evaluations']
        designed = done < search.initial
        rows = search.ask(min(room, *((search.initial - done, design_batch or room) if designed else (batch,))))
        record['expected_gain'] = search.expected_gain
        if search.finished:
            break
        step += 1
        outcomes = evaluate(rows, step)
        for row, (status, message, derived) in zip(rows, outcomes):
            record['evaluations'] += 1
            _append(table, f"run {record['evaluations']}", 'initial' if designed else 'proposal', status, message,
                    dict(zip(search.names, row.tolist())), derived)
        _tell(search, table, len(rows))
        record['best'] = search.best()
        write_json(out_dir / SEARCH_FILE, record)
        if designed and start is None and done + len(rows) >= min(search.initial, evaluations) and all(
                status == _FAILED for status in table['status']):
            raise RunError(f"no run of the first design could be computed; first error: {table['message'][0]}", '')
    record['converged'] = search.finished
    record['stop_reason'] = 'converged' if search.finished else 'max_evaluations'
    record['best'] = search.best()
    try:
        save_surrogate(search.surrogate(), out_dir / SURROGATE_FILE)
        record['surrogate_file'] = str(out_dir / SURROGATE_FILE)
    except ValueError as exc:   # the runs are the result; say why they gave no surrogate
        record['surrogate_error'] = str(exc)
    write_json(out_dir / SEARCH_FILE, record)
    return record


def _call(function, search, row) -> tuple:
    """One outcome of `_optimize`: function at the parameters of the row."""
    try:
        value = function({name: float(number) for name, number in zip(search.names, row)})
    except Exception as exc:   # as a failed run of a model: the search avoids the place and the table names the reason
        return _FAILED, f'{type(exc).__name__}: {exc}', {}
    derived = value if isinstance(value, dict) else {search.result: value}
    missing = [name for name in search.results if name not in derived]
    if missing:
        raise ValueError(f"the function returned no {', '.join(missing)}: it must return a dict with "
                         f"{', '.join(search.results)}" + ('' if len(search.results) > 1 else ', or one number'))
    try:
        derived = {str(name): float(number) for name, number in derived.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError(f'the function must return numbers, got {short_repr(value)}') from exc
    empty = [name for name in search.results if not math.isfinite(derived[name])]
    return (_FAILED, f"{', '.join(empty)} not finite", derived) if empty else (_COMPLETED, '', derived)


def _append(table, label, kind, status, message, parameters, derived):
    for key, entry in (('label', label), ('kind', kind), ('status', status), ('message', message)):
        table[key].append(entry)
    for name, column in table['parameters'].items():
        column.append(parameters[name])
    for name in derived:
        table['derived'].setdefault(name, [math.nan] * (len(table['label']) - 1))
    for name, column in table['derived'].items():
        column.append(derived.get(name, math.nan))


def _tell(search, table, count):
    """Hand the last count rows of the table to the search, a run that did not complete as NaN."""
    completed = [status == _COMPLETED for status in table['status'][-count:]]
    rows = list(zip(*(table['parameters'][name][-count:] for name in search.names)))
    search.tell(rows, {name: [value if good else math.nan
                              for value, good in zip(table['derived'][name][-count:], completed)]
                       for name in search.results})


def _take_over(search, table, start, known):
    """Enter the runs of an earlier report (or of its file) that lie inside the bounds; known: `_optimize`."""
    earlier = (start if isinstance(start, dict) else read_json(start))['table']
    missing = [name for name in search.names if name not in earlier['parameters']]
    missing += [name for name in search.results if name not in earlier['derived']]
    if missing:
        raise ValueError(f"start: its runs do not give {', '.join(missing)}")
    others = [name for name, column in earlier['parameters'].items()
              if name not in search.names and len(set(column)) > 1]
    if others:
        raise ValueError(f"start: {', '.join(others)} varied in its runs but is no parameter of this search")
    taken = 0
    for index, status in enumerate(earlier['status']):
        parameters = {name: float(earlier['parameters'][name][index]) for name in search.names}
        if all(low <= parameters[name] <= high for name, low, high in zip(search.names, search.lower, search.upper)):
            derived = {name: math.nan if column[index] is None else float(column[index])
                       for name, column in earlier['derived'].items() if known is None or name in known}
            _append(table, f'start {index + 1}', 'start', status, earlier['message'][index], parameters, derived)
            taken += 1
    if not taken:
        raise ValueError('start: none of its runs lies inside bounds')
    _tell(search, table, taken)


def _run_rows(spec, names, rows, derived_names, directory, reuse_build, backend, progress, jobs) -> list:
    """[(status, message, {derived value: number})] per row: one parameter study of method 'list'. A study refused as a
    whole (a value of one row that validation rejects) is repeated row by row."""
    study_spec = spec.copy()
    study_spec.study.parameter_study = ParameterStudySpec(
        [VariedParameterSpec(name, values=[float(value) for value in rows[:, index]])
         for index, name in enumerate(names)], LIST, reuse_build=reuse_build, keep_fields=False)
    results = run(study_spec, out_dir=directory, save_arrays=False, snapshots=False, backend=backend,
                  progress=progress, raise_on_failure=False, jobs=jobs)
    try:
        summary, failed = results.summary(), results.status == 'failed'
    finally:
        results.close(copy_to_host=False)
    report = summary.get('parameter_study')
    if report is None:
        if len(rows) == 1:
            return [(_FAILED, str(summary.get('message') or 'the run failed'), {})]
        return [_run_rows(spec, names, rows[index:index + 1], derived_names, directory / f'run_{index + 1}',
                          reuse_build, backend, progress, None)[0] for index in range(len(rows))]
    table = report['table']
    outcomes = [(status, message, {name: float(table['derived'][name][index]) for name in derived_names})
                for index, (status, message) in enumerate(zip(table['status'], table['message']))]
    if failed:   # a check after the study (conservation) of its last computed run
        last = report['run_index']
        outcomes[last] = (_FAILED, str(summary.get('message')), outcomes[last][2])
    if len(outcomes) != len(rows):   # nothing stops a study early here
        raise RunError(f'{directory}: {len(outcomes)} of {len(rows)} runs were reported', '')
    return outcomes
