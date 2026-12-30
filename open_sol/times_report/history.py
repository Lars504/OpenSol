"""First, previous and current run of a model, a module or everything, from the run history (history_store): what the page
of the GUI and `times --history` show.

`query` returns plain JSON data; its keys are read by agents and by the page: add, never rename. A run is compared with
an earlier one only on the same machine, mesh size and timing level, the first run of a program (which compiles) only with
another first one, and one of a self-test (fewer snapshots) only with another of a self-test: otherwise the verdict is
'not comparable' and `differs` says why. Of a self-test and a plain run that differ in nothing else the solver steps are
compared (`steps`). What counts as noise comes from runs of the same program in the history, where there are enough."""
import math
import time
from pathlib import Path

import numpy as np

from ..solvers.residual_check import CHECK_PHASE
from . import history_store as store
from . import tables

FORMAT, VERSION = 'open_sol.run_history', 1
SERIES_RUNS = ('first', 'previous', 'current')
FASTER, SLOWER, SAME = 'faster', 'slower', 'same'
NO_EARLIER, NOT_COMPARABLE, NOT_COMPLETED = 'no earlier run', 'not comparable', 'not completed'
VERDICTS = (SLOWER, FASTER, SAME, NOT_COMPARABLE, NOT_COMPLETED, NO_EARLIER)
OWN_PAIRS = 4          # pairs of runs of the same program a series needs for a noise of its own
POOLED_PAIRS = 8       # .. else so many of other models of the same back end and about the same length
POOL_WINDOW = 3.0      # about the same: within this factor
SCATTER_WIDTH = 3.0    # a change is this many times the scatter of two equal runs
SMALLEST_BAND = 1.05
_LIGHT = ('model', 'problem', 'choice', 'backend', 'title', 'choice_text', 'modules', 'types', 'as_file', 'as_written',
          'measured', 'status', 'seconds', 'declared_first', 'via', 'process', 'warm', 'timing', 'version', 'commit_id',
          'uncommitted', 'machine', 'versions', 'cells', 'repeats', 'file')


# ---- the short form of a record ----
def brief_of(record) -> dict:
    """{seconds (without the first imports), steps {box of the solve flow: {title, method (solvers), seconds, iterations,
    size, size_kind}}, iterations (sum), memory_bytes (peak of the whole program), device_bytes, unconverged (solves)}."""
    steps, checked = {}, 0.0
    for step in tables.steps_of({'record': record, 'name': '', 'variant': None, 'run': None}):
        seconds = step.seconds
        if CHECK_PHASE in step.phases:   # only a comparison checks its solves
            checked += step.phases[CHECK_PHASE]['seconds']
            seconds -= step.phases[CHECK_PHASE]['seconds']
        entry = {'title': step.title, 'method': step.method or None, 'seconds': seconds,
                 'iterations': tables.iterations_of(step), 'size': step.size, 'size_kind': step.size_kind}
        steps[step.key] = {key: value for key, value in entry.items() if value is not None}
    counts = [entry['iterations'] for entry in steps.values() if 'iterations' in entry]
    memory = record['memory']
    return {'seconds': record['wall_seconds'] - (record['first_call'].get('imports_seconds') or 0.0) - checked,
            'steps': steps, 'iterations': sum(counts) if counts else None, 'memory_bytes': memory.get('peak_bytes'),
            'device_bytes': memory.get('device_peak_bytes'),
            'unconverged': sum(solver['counters'].get(name) or 0 for solver in record['solvers'].values()
                               for name in ('unconverged_solves', 'eigen_unconverged'))}


# ---- the query ----
def query(model=None, module=None, steps=True, models=None, name='chosen models') -> dict:
    """The history of one model (a model file, an example as 'heat/slab.json', a self-test as 'case/run'; with every
    problem it had), of one module (examples/<module> and the self-tests and own models of its physics; or one physics
    type), else of everything (the newest problem of every model). steps False: the runs without `steps` and `libraries` (a
    long list is much smaller; what changed is still under against_...). models: only these keys, as the scope `name`.

    {format, version, created, scope {kind model | module | models | all, name}, models [...], summary, notes}
    model:   {model (key), group (example | selftest | file), name, title, file, modules, types, problem, as_file (the
             problem is the model file's own, not one of --set or another mesh), changed (None, or since when the file
             differs from what ran: only for one model), earlier [{problem, runs, last, seconds}] (other problems of
             the model: never compared), series [...] (the solvers as the model has them first, then by time)}
    series:  {choice (key), solver (what was asked for, 'Automatic'), as_written, backend, runs (that are stored),
             noise_ratio, noise_from, first, previous, current (a run or None; first and previous: the oldest and the last completed one
             before the current that can be compared with it, if any; or the declared first), against_previous, against_first}
    run:     {id, measured, status, seconds (without first imports), steps {box: {title, method, seconds, iterations,
             size, size_kind}}, iterations, memory_bytes, device_bytes, unconverged (solves that missed their tolerance), cells, ran {solver box: method}, via, warm (not
             the first run of its program), timing, version, commit, uncommitted, machine {cpu, gpu, threads}, libraries}
    against: {verdict (VERDICTS), ratio (now / before), difference_seconds, differs [{what, text, blocks}], steps [{step,
             title, seconds_before, seconds, ratio, verdict, iterations_before, iterations}] (those that changed; of a
             self-test and a plain run only solver steps, though the verdict is 'not comparable')}
    summary: {models, verdicts {verdict: count of the series as written, against the previous run}, against_previous,
             against_first {models, seconds_before, seconds} (sums over what can be compared)}"""
    if sum(item is not None for item in (model, module, models)) > 1:
        raise ValueError('ask for one model, for one module or for some models')
    runs = store.rows(columns=_LIGHT)
    if models is None:
        chosen, scope = _in_scope(runs, model, module)
    else:
        chosen, scope = [run for run in runs if run['model'] in set(models)], {'kind': 'models', 'name': name}
    noise = _Noise(runs)
    by_problem = {}
    for run in chosen:
        by_problem.setdefault(run['model'], {}).setdefault(run['problem'], []).append(run)
    entries = []
    for problems in by_problem.values():
        order = sorted(problems, key=lambda key: (max(run['as_file'] for run in problems[key]), problems[key][-1]['id']),
                       reverse=True)
        for problem in order if model is not None else order[:1]:
            entries.append((problems, problem))
    briefs = _briefs([run for problems, problem in entries for series in _series(problems[problem])
                      for run in _chosen(series).values() if run])
    found = [_model(problems, problem, noise, briefs) for problems, problem in entries]
    if model is not None and found:
        found[0]['changed'] = _file_changed(found[0])
    if not steps:
        for run in (series[key] for entry in found for series in entry['series'] for key in SERIES_RUNS):
            if run is not None:
                run.pop('steps', None)
                run.pop('libraries', None)
    found.sort(key=lambda entry: (entry['group'], entry['name'], not entry['as_file']))
    return {'format': FORMAT, 'version': VERSION, 'created': _clock(time.time()), 'scope': scope, 'models': found,
            'summary': _summary(found), 'notes': _notes(found, scope, runs)}


def catalog() -> dict:
    """What can be asked for: {modules [{name, models}], models [{model, group, name, title, modules, last}]} (newest
    first), for the choice of a scope."""
    models, modules = {}, {}
    for run in store.rows(columns=('model', 'title', 'modules', 'measured')):
        models[run['model']] = run
    for run in models.values():
        for name in _names(run['modules']):
            modules[name] = modules.get(name, 0) + 1
    return {'modules': [{'name': name, 'models': modules[name]} for name in sorted(modules)],
            'models': [{'model': run['model'], 'group': run['model'].partition('/')[0], 'name': _name(run['model']),
                        'title': run['title'], 'modules': _names(run['modules']), 'last': _clock(run['measured'])}
                       for run in sorted(models.values(), key=lambda run: -run['measured'])]}


def shared(result) -> dict:
    """The result without the folders of the user, for a file that may be sent on."""
    return {**result, 'models': [{**entry, 'file': None, 'model': f"{entry['group']}/{entry['name']}"}
                                 for entry in result['models']]}


def _in_scope(runs, model, module) -> tuple:
    if model is not None:
        known = {run['model'] for run in runs}
        key = next((key for key in _keys(model) if key in known), None) or _by_stem(str(model), known)
        return ([run for run in runs if run['model'] == key],
                {'kind': 'model', 'name': _name(key) if key else str(model)})
    if module is None:
        return runs, {'kind': 'all', 'name': 'all models'}
    found = [run for run in runs if module in _names(run['modules'])] or [run for run in runs
                                                                          if module in _names(run['types'])]
    return found, {'kind': 'module', 'name': module}


def _keys(model) -> list:
    """The keys a name of a model may stand for."""
    text = str(model).replace('\\', '/')
    below = text.removeprefix('examples/')
    stems = [below] if below.endswith('.json') else [below, f'{below}.json']
    return [text, store.model_key(model), *(f'{store.EXAMPLE}/{stem}' for stem in stems), f'{store.SELFTEST}/{text}']


def _by_stem(text, known):
    """The one model of this bare name ('thermal_noise_slab'), None without one; ValueError when there are several."""
    if '/' in text or '\\' in text or Path(text).exists():
        return None
    found = sorted(key for key in known if text in (_name(key).rpartition('/')[2], Path(_name(key)).stem))
    if len(found) > 1:
        raise ValueError(f"'{text}' may be {', '.join(map(_name, found))}: name one")
    return found[0] if found else None


def _name(key) -> str:
    group, _, rest = key.partition('/')
    return rest.rpartition('/')[2].rpartition('\\')[2] if group == store.FILE else rest


def _names(listed) -> list:
    return [name for name in listed.split('|') if name]


def _clock(seconds) -> str:
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(seconds))


def _briefs(runs) -> dict:
    wanted = {run['id'] for run in runs}
    if not wanted:
        return {}
    return {row['id']: store.unpacked(row['brief']) for row in store.rows(
        'id >= ? AND id <= ?', [min(wanted), max(wanted)], ('brief',)) if row['id'] in wanted}


def _series(runs) -> list:
    found = {}
    for run in runs:
        found.setdefault((run['choice'], run['backend']), []).append(run)
    return list(found.values())


def _chosen(series) -> dict:
    """The newest run, and of the completed ones before it that it can be compared with (of all of them, when there is
    none) the last and the oldest; a declared first run is the first whatever it is."""
    done = [run for run in series if run['status'] == store.COMPLETED]
    current = series[-1]
    before = [run for run in done if run is not current]
    before = [run for run in before if store.conditions_of(run) == store.conditions_of(current)] or before
    first = next((run for run in done if run['declared_first']), before[0] if before else done[0] if done else None)
    return {'first': first, 'previous': before[-1] if before else None, 'current': current}


def _model(problems, problem, noise, briefs) -> dict:
    runs = problems[problem]
    last = runs[-1]
    series = [_series_entry(entry, noise, briefs) for entry in _series(runs)]
    series.sort(key=lambda entry: (not entry['as_written'], entry['current']['seconds']))
    earlier = [{'problem': key, 'runs': len(other), 'last': _clock(other[-1]['measured']),
                'as_file': bool(other[-1]['as_file']), 'seconds': tables.short(other[-1]['seconds'])}
               for key, other in problems.items() if key != problem]
    return {'model': last['model'], 'group': last['model'].partition('/')[0], 'name': _name(last['model']),
            'title': last['title'], 'file': last['file'], 'modules': _names(last['modules']), 'types': _names(last['types']),
            'problem': problem, 'as_file': bool(last['as_file']), 'changed': None,
            'earlier': sorted(earlier, key=lambda entry: entry['last'], reverse=True), 'series': series}


def _series_entry(series, noise, briefs) -> dict:
    chosen = _chosen(series)
    current = series[-1]
    band, source = noise.band(current)
    shown = {name: None if run is None else _run(run, briefs[run['id']]) for name, run in chosen.items()}
    return {'choice': current['choice'], 'solver': current['choice_text'], 'as_written': bool(current['as_written']),
            'backend': current['backend'], 'runs': len(series), 'noise_ratio': tables.short(band), 'noise_from': source,
            **shown, 'against_previous': _against(shown['previous'], shown['current'], band),
            'against_first': _against(shown['first'], shown['current'], band)}


def _run(run, brief) -> dict:
    return {'id': run['id'], 'measured': _clock(run['measured']), 'status': run['status'],
            'seconds': tables.short(brief['seconds']),
            'steps': {key: {**step, 'seconds': tables.short(step['seconds'])} for key, step in brief['steps'].items()},
            'iterations': brief['iterations'], 'memory_bytes': brief['memory_bytes'],
            'device_bytes': brief['device_bytes'], 'unconverged': brief.get('unconverged', 0), 'cells': run['cells'],
            'ran': {key: step['method'] for key, step in brief['steps'].items() if step.get('method')},
            'via': run['via'], 'warm': bool(run['warm']), 'timing': run['timing'], 'version': run['version'],
            'commit': run['commit_id'], 'uncommitted': None if run['uncommitted'] is None else bool(run['uncommitted']),
            'machine': store.loads(run['machine']), 'libraries': store.loads(run['versions'])}


# ---- the comparison ----
def _against(before, now, band) -> dict:
    result = {'verdict': NO_EARLIER, 'ratio': None, 'difference_seconds': None, 'differs': [], 'steps': []}
    if now['status'] != store.COMPLETED:
        return {**result, 'verdict': NOT_COMPLETED}
    if before is None or before['id'] == now['id']:
        return result
    differs = _differs(before, now)
    result.update(ratio=_ratio(before['seconds'], now['seconds']), differs=differs,
                  difference_seconds=tables.short(now['seconds'] - before['seconds']))
    blocked, step_band = {entry['what'] for entry in differs if entry['blocks']}, max(band, tables.CHANGE_BAND)
    if blocked == {'via'}:   # its solvers do the same work, its results and model checks do not
        solvers = [{key: step for key, step in run['steps'].items() if key.startswith('solver:')} for run in (before, now)]
        return {**result, 'verdict': NOT_COMPARABLE, 'steps': _changed_steps(*solvers, step_band)}
    if blocked:
        return {**result, 'verdict': NOT_COMPARABLE}
    return {**result, 'verdict': _verdict(before['seconds'], now['seconds'], band),
            'steps': _changed_steps(before['steps'], now['steps'], step_band)}


def _verdict(before, now, band) -> str:
    if abs(now - before) < tables.NOISE_SECONDS or before <= 0.0 and now <= 0.0:
        return SAME
    if before <= 0.0 or now / before > band:
        return SLOWER
    return FASTER if now / before < 1.0 / band else SAME


def _ratio(before, now):
    return tables.short(now / before) if before > 0.0 else None


def _changed_steps(before, now, band) -> list:
    found = []
    for key in dict.fromkeys((*before, *now)):
        old, new = before.get(key) or {}, now.get(key) or {}
        seconds = old.get('seconds', 0.0), new.get('seconds', 0.0)
        counts = old.get('iterations'), new.get('iterations')
        verdict = _verdict(*seconds, band)
        if verdict == SAME and not (None not in counts and max(counts) > 1.1 * min(counts)):
            continue
        found.append({'step': key, 'title': (new or old)['title'], 'seconds_before': seconds[0], 'seconds': seconds[1],
                      'ratio': _ratio(*seconds), 'verdict': 'other iterations' if verdict == SAME else verdict,
                      'iterations_before': counts[0], 'iterations': counts[1]})
    return sorted(found, key=lambda entry: -abs(entry['seconds'] - entry['seconds_before']))


def _differs(before, now) -> list:
    """What else changed between two runs; blocks: their times cannot be compared."""
    found = []

    def tell(what, text, blocks=False):
        found.append({'what': what, 'text': text, 'blocks': blocks})
    for key, word in (('gpu', 'graphics card'), ('cpu', 'processor'), ('threads', 'number of threads')):
        old, new = before['machine'].get(key), now['machine'].get(key)
        if old != new:
            tell('machine', f"other {word}: {old or 'none'} before, {new or 'none'} now", True)
    if before['timing'] != now['timing']:
        tell('timing', f"other timing level: {before['timing']} before, {now['timing']} now", True)
    if before['cells'] != now['cells']:
        tell('mesh', f"other mesh: {before['cells']} cells before, {now['cells']} now", True)
    if bool(before['unconverged']) != bool(now['unconverged']):
        tell('convergence', f"{before['unconverged'] or 'no'} solves without convergence before, "
                            f"{now['unconverged'] or 'none'} now", True)
    for key in dict.fromkeys((*before['ran'], *now['ran'])):
        old, new = before['ran'].get(key), now['ran'].get(key)
        if old != new:
            title = (now['steps'].get(key) or before['steps'].get(key))['title']
            tell('solver', f"{title}: {old or 'none'} before, {new or 'none'} now")
    if (before['version'], before['commit']) != (now['version'], now['commit']):
        tell('version', f'other version: {_version(before)} before, {_version(now)} now')
    elif before['uncommitted'] or now['uncommitted']:
        tell('version', f'program files differ from commit {now["commit"]}')
    libraries = [f'{name} {before["libraries"][name]} before, {version} now' for name, version in now['libraries'].items()
                 if before['libraries'].get(name, version) != version and name not in ('open_sol', 'call_trace')]
    if libraries:
        tell('libraries', '; '.join(libraries))
    if before['warm'] != now['warm']:
        tell('warm', f"the first run of its program {'before' if now['warm'] else 'now'}, a later one "
                     f"{'now' if now['warm'] else 'before'}: the first one also compiles", True)
    if (before['via'] == 'selftest') != (now['via'] == 'selftest'):
        tell('via', f"by {'the self-test' if before['via'] == 'selftest' else 'a run'} before, by "
                    f"{'the self-test' if now['via'] == 'selftest' else 'a run'} now: a self-test keeps fewer "
                    'snapshots, so at most the solver steps are compared', True)
    slow = [store.slowly_traced(run['via'], run['libraries']) for run in (before, now)]
    if slow[0] != slow[1]:
        tell('trace', f"the self-test {'before' if slow[0] else 'now'} was told every call of a function, which is slower",
             True)
    if (before['via'] == 'gui') != (now['via'] == 'gui') and 'selftest' not in (before['via'], now['via']):
        tell('via', f"in the GUI {'before' if before['via'] == 'gui' else 'now'}, which draws meanwhile, and not "
                    f"{'now' if before['via'] == 'gui' else 'before'}")
    return found


def _version(run) -> str:
    return ' '.join(filter(None, (run['version'], run['commit'], 'with edits' if run['uncommitted'] else None)))


class _Noise:
    """How much two runs of the same program differ, as a ratio: from the history where it has enough of them."""

    def __init__(self, runs):
        self._own, pool, last = {}, {}, {}
        for run in runs:
            if run['status'] != store.COMPLETED or run['seconds'] <= 0.0:
                continue
            key = tuple(run[name] for name in ('model', 'problem', 'choice', 'backend'))
            before, last[key] = last.get(key), run
            logs = [math.log(seconds / run['seconds']) for seconds in store.loads(run['repeats']) if seconds > 0.0]
            if before is not None and _same_program(before, run):
                logs.append(math.log(run['seconds'] / before['seconds']))
            self._own.setdefault(key, []).extend(map(abs, logs))
            pool.setdefault(run['backend'], []).extend((run['seconds'], abs(log)) for log in logs)
        self._pool = {}
        for backend, pairs in pool.items():
            pairs = np.array(sorted(pairs)).reshape(-1, 2)
            self._pool[backend] = pairs[:, 0], pairs[:, 1]

    def band(self, run) -> tuple:
        """(ratio from which a change counts, where it comes from)."""
        key = tuple(run[name] for name in ('model', 'problem', 'choice', 'backend'))
        own = self._own.get(key, ())
        if len(own) >= OWN_PAIRS:
            return self._ratio(own), f'{len(own)} repeats of this run'
        lengths, logs = self._pool.get(run['backend'], ((), ()))
        pooled = logs[slice(*np.searchsorted(lengths, (run['seconds'] / POOL_WINDOW, run['seconds'] * POOL_WINDOW)))]
        if len(pooled) >= POOLED_PAIRS:
            return self._ratio(pooled), f'{len(pooled)} repeats of runs of similar length'
        return tables.CHANGE_BAND, 'assumed: too few repeats in the history'

    @staticmethod
    def _ratio(logs):
        return max(math.exp(SCATTER_WIDTH * 1.4826 * float(np.median(logs))), SMALLEST_BAND)


def _same_program(before, run) -> bool:
    same = before['versions'] == run['versions'] and store.conditions_of(before) == store.conditions_of(run)
    return same and (before['process'] == run['process'] or (
        run['commit_id'] is not None and before['commit_id'] == run['commit_id']
        and not before['uncommitted'] and not run['uncommitted']))


# ---- around it ----
def _file_changed(entry):
    """'the model file differs from what ran last', None when it does not (or there is no file any more)."""
    if entry['file'] is None or not Path(entry['file']).is_file():
        return None
    from ..io.model_io import load_model
    if not entry['as_file'] or store.problem_digest(load_model(entry['file'])) == entry['problem']:
        return None
    return f"the model file was changed after its last run ({entry['series'][0]['current']['measured']})"


def _summary(models) -> dict:
    verdicts, sums = dict.fromkeys(VERDICTS, 0), {}
    written = [entry['series'][0] for entry in models if entry['series'][0]['as_written'] and entry['as_file']]
    for series in written:
        verdicts[series['against_previous']['verdict']] += 1
    for name in ('previous', 'first'):
        pairs = [(series[name]['seconds'], series['current']['seconds']) for series in written
                 if series[f'against_{name}']['verdict'] in (SLOWER, FASTER, SAME)]
        sums[f'against_{name}'] = {'models': len(pairs), 'seconds_before': tables.short(sum((pair[0] for pair in pairs), 0.0)),
                                   'seconds': tables.short(sum((pair[1] for pair in pairs), 0.0))}
    return {'models': len({entry['model'] for entry in models}), 'verdicts': verdicts, **sums}


def _notes(models, scope, runs) -> list:
    notes = []
    if not models and runs:
        modules = sorted({name for run in runs for name in _names(run['modules'])})
        return [f"no runs of the {scope['kind']} '{scope['name']}' in the run history; modules with runs: "
                f"{', '.join(modules) or 'none'}"]
    if not models:
        file = store.path()
        return ['The run history is switched off.' if file is None else
                'No runs yet: every run of a model that has a file is recorded.']
    changed = [entry for entry in models if any(other['as_file'] for other in entry['earlier']) and entry['as_file']]
    if changed:
        notes.append(f"{len(changed)} model{'s were' if len(changed) != 1 else ' was'} changed: the runs from before are "
                     f"not compared ({', '.join(entry['name'] for entry in changed[:5])}"
                     f"{', ...' if len(changed) > 5 else ''})")
    blocked = {difference['text'] for entry in models for series in entry['series']
               for difference in series['against_previous']['differs'] if difference['blocks']
               and difference['what'] == 'machine'}
    notes += [f'not compared: {text}' for text in sorted(blocked)]
    return notes

