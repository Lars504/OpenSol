"""One command over the examples of a module: `run --module` measures each of them once more, `compare --module` runs one
kind of solver step of each with every choice. The plan (what runs, what is left out and why, how long) comes first; every
example ends in a folder of its own and in SERIES_FILE, so the same command goes on where it was stopped."""
import csv
import dataclasses
import fnmatch
import functools
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..app_state.examples import EXAMPLES_DIR, model_files
from ..core.child_process import output_environment, start_process, stop_process
from ..core.time_estimate import format_seconds
from ..io.model_io import load_model
from ..io.results_io import SUMMARY_FILE, write_json
from ..model.estimates import estimate_model
from ..model.expressions import error_message
from ..model.schema import get_registry, solver_backend
from ..times_report import history, history_store
from . import report
from .catalog import box_choices, gpu_missing, solver_boxes
from .runner import (DEFAULT_TIMEOUT, LONG_CASES, LONG_SECONDS, PACKAGE_PARENT, Comparison, estimate_record, file_name,
                     log_tail, matches)

ALL = 'all'
SERIES_FILE, CSV_FILE, PAGE_FILE = 'series.json', 'series.csv', 'series.html'
FORMAT, FORMAT_VERSION = 'open_sol.module_series', 1
KILL_SECONDS = 60.0        # a run that has not stopped itself so long after its time limit is ended
WRITTEN = 'as written'
CASE_COLUMNS = ('example', 'step', 'method', 'size', 'state', 'whole_run', 'this_step', 'speed_up', 'results',
                'peak_memory', 'reason')
METHOD_COLUMNS = ('step', 'method', 'examples', 'done', 'other_results', 'not_done', 'fastest', 'speed_up', 'speed_up_low',
                  'speed_up_high')


@dataclasses.dataclass
class Entry:
    """One example of the series (of `compare`: one of its solver steps). key: digest of what it computes and with which
    program; reason: why it is left out ('' : it runs); seconds: the estimate, None without one."""
    example: str
    path: Path
    folder: Path
    spec: object = None
    step: str = ''
    kind: str = ''
    key: str = ''
    reason: str = ''
    seconds: float | None = None
    cases: int = 1
    comparison: object = None
    done: dict | None = None      # its record of an earlier call that still holds


# ---- which examples ----
def example_models(module) -> list:
    """[(name below examples/, path)] of a module: a folder of examples/, a pattern as 'heat/slab*', or 'all'."""
    files = [(path.relative_to(EXAMPLES_DIR).as_posix(), path) for path in model_files(EXAMPLES_DIR)]
    if not files:
        raise ValueError(f'there are no examples in {EXAMPLES_DIR}: --module needs a checkout of the repository')
    text = module.strip('/')
    patterns = ('*',) if module == ALL else (text, f'{text}.json', f'{text}/*')
    found = [item for item in files if any(fnmatch.fnmatchcase(item[0], pattern) for pattern in patterns)]
    if not found:
        modules = sorted({name.split('/')[0] for name, _path in files})
        raise ValueError(f"no examples in '{module}'; modules: {', '.join(modules)}, "
                         f"{ALL}, or a pattern as 'heat/slab*'")
    return found


def _loaded(module, out_dir, backend=None):
    """An Entry per example, with the reason where it cannot run here."""
    entries = []
    for name, path in example_models(module):
        entry = Entry(name, path, Path(out_dir) / Path(name).with_suffix(''))
        entries.append(entry)
        try:
            entry.spec = load_model(path)
        except (OSError, ValueError) as error:
            entry.reason = f'cannot be loaded: {error_message(error)}'
            continue
        if backend is not None:
            entry.spec.solver_defaults.backend = backend
        if solver_backend(entry.spec) == 'gpu' and (missing := gpu_missing()):
            entry.reason = f'needs the graphics card: {missing}'
    return entries


@functools.lru_cache(maxsize=1)
def program_digest() -> str:
    """Digest of the program files as they are (path, size, time of change): another program measures again."""
    package = PACKAGE_PARENT / 'open_sol'
    found = [(path.relative_to(package).as_posix(), (state := path.stat()).st_size, state.st_mtime_ns)
             for path in sorted(package.rglob('*.py'))]
    return hashlib.sha1(json.dumps(found).encode()).hexdigest()


def _key(spec, *settings) -> str:
    return hashlib.sha1(json.dumps([program_digest(), spec.to_dict(), settings], sort_keys=True, default=str).encode()).hexdigest()


def default_folder(module, what) -> Path:
    """./heat_run_out, ./heat_compare_out: git-ignored names in a checkout."""
    return Path(f'{file_name(module)}_{what}_out')


# ---- the series ----
class Series:
    """The entries of one command: `plan_lines` and `long_reason` before, `run` does it, `lines` after."""

    def __init__(self, kind, module, out_dir, entries, reset=False):
        self.kind, self.module, self.out_dir, self.entries = kind, module, Path(out_dir), entries
        self.record = {'format': FORMAT, 'version': FORMAT_VERSION, 'kind': kind, 'module': module, 'state': 'planned',
                       'entries': {}}
        earlier = self._earlier()
        for entry in entries:
            before = earlier.get(self._name(entry))
            if before is not None and not reset and not entry.reason and before['key'] == entry.key and self._holds(entry, before):
                entry.done = before

    def _name(self, entry):
        return entry.folder.relative_to(self.out_dir).as_posix()

    def _holds(self, entry, before) -> bool:
        return before['state'] in ('finished', 'completed')

    def _earlier(self) -> dict:
        path = self.out_dir / SERIES_FILE
        if not path.is_file():
            if self.out_dir.is_dir() and any(self.out_dir.iterdir()):
                raise ValueError(f'{self.out_dir} holds something else (no {SERIES_FILE}): choose another folder with --out')
            return {}
        record = json.loads(path.read_text(encoding='utf-8'))
        if (record.get('format'), record.get('version'), record.get('kind')) != (FORMAT, FORMAT_VERSION, self.kind):
            raise ValueError(f'{path} is of another command or version: choose another folder with --out')
        return record['entries']

    @property
    def planned(self) -> list:
        return [entry for entry in self.entries if not entry.reason and entry.done is None]

    def seconds(self) -> tuple:
        """(sum of the estimates of what runs, number of entries without one)."""
        known = [entry.seconds for entry in self.planned if entry.seconds is not None]
        return sum(known), len(self.planned) - len(known)

    def long_reason(self) -> str:
        cases, (seconds, _unknown) = sum(entry.cases for entry in self.planned), self.seconds()
        if cases > LONG_CASES:
            return f'{cases} runs' if self.kind == 'run' else f'{cases} cases'
        return f'about {format_seconds(seconds)} by the estimate' if seconds > LONG_SECONDS else ''

    def plan_lines(self) -> list:
        planned, (seconds, unknown) = self.planned, self.seconds()
        cases = sum(entry.cases for entry in planned)
        what = f"{len({entry.example for entry in planned})} of {len({entry.example for entry in self.entries})} examples"
        if self.kind == 'compare':
            what += f', {cases} cases'
        time_text = f'about {format_seconds(seconds)} of computing (estimate)' if len(planned) > unknown else 'no estimate'
        if unknown and len(planned) > unknown:
            time_text += f', and {unknown} without an estimate'
        lines = [f'{self.module}: {what}, one after the other; {time_text}, and the start of a program for each'
                 if planned else f'{self.module}: nothing to run']
        reused = sum(1 for entry in self.entries if entry.done is not None)
        if reused:
            lines.append(f'  {reused} done already in {self.out_dir} with the same model and program: not run again '
                         '(--reset runs them)')
        reasons = {}
        for entry in self.entries:
            if entry.reason:
                reasons.setdefault(entry.reason, []).append(entry.example)
        lines += [f"  left out: {', '.join(names[:3])}{f' and {len(names) - 3} more' if len(names) > 3 else ''}: "
                  f'{report.one_line(reason)}' for reason, names in reasons.items()]
        return lines

    def run(self, tell) -> None:
        """Run what is planned; tell(line) per example. The files are up to date after every example, also when this
        raises (KeyboardInterrupt)."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for entry in self.entries:
            if entry.done is not None:
                self.record['entries'][self._name(entry)] = entry.done
        self.record['state'] = 'running'
        self._write()
        planned = self.planned
        try:
            for number, entry in enumerate(planned, 1):
                left = [item.seconds for item in planned[number - 1:] if item.seconds is not None]
                tell(f"{number}/{len(planned)} {entry.example}{f', {entry.step}' if entry.step else ''}"
                     + (f'  (about {format_seconds(sum(left))} left)' if left else ''))
                result = {'example': entry.example, 'key': entry.key, **self._run_entry(entry, tell)}
                self.record['entries'][self._name(entry)] = result
                self._write()
            self.record['state'] = 'finished'
        except KeyboardInterrupt:
            self.record['state'] = 'cancelled'
            raise
        finally:
            self._write()

    def _write(self):
        write_json(self.out_dir / SERIES_FILE, self.record)


class RunSeries(Series):
    """Every example once in a program of its own, as `run EXAMPLE --no-arrays`: that program adds the run to the history."""

    def __init__(self, module, out_dir, limit=None, timing='basic', backend=None, reset=False):
        if not history_store.enabled():
            raise ValueError(f'the run history is switched off ({history_store.VARIABLE}): run --module has nothing to renew')
        self.limit, self.timing, self.backend = DEFAULT_TIMEOUT if limit is None else limit, timing, backend
        entries, registry, before = _loaded(module, out_dir, backend), get_registry(), _last_seconds()
        for entry in entries:
            if entry.reason:
                continue
            entry.key = _key(entry.spec, timing)
            entry.seconds = before.get((entry.example, solver_backend(entry.spec), history_store.problem_digest(entry.spec)))
            if entry.seconds is None:
                entry.seconds = estimate_record(entry.spec, estimate_model(entry.spec, registry), 0)['seconds']
            if entry.seconds is not None:
                entry.seconds = min(entry.seconds, self.limit)
        super().__init__('run', module, out_dir, entries, reset)

    def _holds(self, entry, before) -> bool:
        return before['state'] == 'completed' or before['state'] == 'timeout' and before['limit'] >= self.limit

    def _run_entry(self, entry, tell) -> dict:
        if entry.folder.exists():
            shutil.rmtree(entry.folder)
        entry.folder.mkdir(parents=True)
        command = [sys.executable, '-m', 'open_sol', 'run', str(entry.path), '--out', str(entry.folder.resolve()), '--no-arrays',
                   '--max-wall-time', repr(self.limit), '--timing', self.timing,
                   *(('--backend', self.backend) if self.backend else ())]
        started = time.perf_counter()
        ended_by_us = False
        with open(entry.folder / 'program.txt', 'wb') as output:
            process = start_process(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, env={
                **os.environ, **output_environment(),
                'PYTHONPATH': os.pathsep.join(filter(None, (str(PACKAGE_PARENT), os.environ.get('PYTHONPATH'))))})
            try:
                process.wait(self.limit + KILL_SECONDS)
            except subprocess.TimeoutExpired:
                ended_by_us = True
            finally:   # also on KeyboardInterrupt
                stop_process(process)
        seconds, summary_path = time.perf_counter() - started, entry.folder / SUMMARY_FILE
        if summary_path.is_file() and not ended_by_us:
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
            state, message = summary['status'], summary.get('message') or ''
            seconds = (summary.get('run_times') or {}).get('wall_seconds', seconds)
        else:   # it left no record of itself
            state = 'timeout' if ended_by_us else 'crashed'
            message = '' if ended_by_us else f'exit code {process.returncode}: {log_tail(entry.folder / "program.txt")}'
            history_store.add_stopped(history_store.origin(entry.spec, entry.path), state, seconds, solver_backend(entry.spec),
                                      {item.name: item.type for item in entry.spec.physics}, 'run', entry.spec.study.type)
        tell(f"  {state}, {format_seconds(seconds)}{f': {report.one_line(message)}' if message and state != 'completed' else ''}")
        return {'state': state, 'seconds': seconds, 'message': message, 'limit': self.limit}

    def result(self) -> dict:
        """history.query of the models of this series."""
        return history.query(models=[history_store.model_key(entry.path) for entry in self.entries], name=self.module)

    def failed(self) -> int:
        return sum(1 for entry in self.record['entries'].values() if entry['state'] != 'completed')


def _last_seconds() -> dict:
    """{(example, back end, problem): seconds of its last completed run as written} of the history."""
    return {(row['model'].removeprefix(f'{history_store.EXAMPLE}/'), row['backend'], row['problem']): row['seconds']
            for row in history_store.rows('status = ? AND as_written = 1', [history_store.COMPLETED],
                                          ('model', 'backend', 'problem', 'seconds'))}


# ---- compare ----
def step_kinds(spec, registry) -> list:
    """[(kind as 'heat:linear' (physics type and role), Box)] of a model."""
    return [(f'{spec.physics_by_name(box.physics).type}:{box.role}', box) for box in solver_boxes(spec, registry)]


def listed_steps(module, backends=None) -> list:
    """Lines: every kind of solver step of the examples of a module, with the number of examples and the choices that can
    run in at least one of them."""
    registry, found, left_out = get_registry(), {}, 0
    for entry in _loaded(module, '.'):
        if entry.reason:
            left_out += 1
            continue
        for kind, box in step_kinds(entry.spec, registry):
            names, choices = found.setdefault(kind, (set(), {}))
            names.add(entry.example)
            choices.update(dict.fromkeys(choice.row for choice in box_choices(entry.spec, registry, box, backends)[0]
                                         if not choice.reason))
    lines = [f'solver steps of the examples in {module} (--step KIND compares one, --step ROLE one of every physics):']
    lines += [f"  {kind:<40} {len(names)} example{'s' if len(names) != 1 else ''}; choices: {', '.join(choices)}"
              for kind, (names, choices) in sorted(found.items())]
    return lines + ([f'  {left_out} examples cannot run here'] if left_out else [])


class CompareSeries(Series):
    """runner.Comparison of every solver step of one kind in the examples of a module."""

    def __init__(self, module, step, settings, out_dir, reset=False):
        registry, entries, kinds, used = get_registry(), [], set(), set()
        for model in _loaded(module, out_dir):
            if model.reason:
                entries.append(model)
                continue
            boxes = step_kinds(model.spec, registry)
            kinds.update(kind for kind, _box in boxes)
            chosen = [(kind, box) for kind, box in boxes if any(fnmatch.fnmatchcase(name, step)
                                                                for name in (kind, box.role, box.key))]
            for kind, box in chosen:
                entry = dataclasses.replace(model, step=box.key, kind=kind)
                if len(chosen) > 1:
                    entry.folder = model.folder / box.key.replace(':', '_')
                entry.key = _key(entry.spec, box.key, dataclasses.asdict(settings))
                used.update(self._plan(entry, box, settings, registry))
                entries.append(entry)
        if not any(entry.step for entry in entries):
            raise ValueError(f"no example in '{module}' has a solver step '{step}'; it has: {', '.join(sorted(kinds)) or 'none'}")
        if nowhere := [pattern for pattern in settings.choices if pattern not in used]:
            raise ValueError(f"no example in '{module}' has a choice {', '.join(map(repr, nowhere))} for this step; "
                             'without --step the choices are listed')
        super().__init__('compare', module, out_dir, entries, reset)

    @staticmethod
    def _plan(entry, box, settings, registry) -> list:
        """Plan the comparison of an entry, or say why there is none -> the --choices patterns this model has."""
        patterns = [pattern for pattern in settings.choices if any(
            matches(choice, pattern) for choice in box_choices(entry.spec, registry, box, settings.backends)[0])]
        if settings.choices and not patterns:
            entry.reason = 'has none of the choices asked for'
            return patterns
        settings = dataclasses.replace(settings, choices=tuple(patterns))
        try:
            comparison = Comparison(entry.spec, entry.step, settings, registry, entry.example, model_file=entry.path)
        except ValueError as error:   # a choice this step does not have, a model that cannot run
            entry.reason = error_message(error)
            return patterns
        planned = comparison.planned
        if len({case['row'] for case in planned}) < 2 and not settings.checkout and len(settings.sizes) < 2:
            entry.reason = 'no other choice than the one in use can run'
            return patterns
        entry.comparison, entry.cases, entry.seconds = comparison, len(planned), comparison.estimated_seconds()
        return patterns

    def _run_entry(self, entry, tell) -> dict:
        told = {}

        def changed(comparison):
            for case in comparison.record['cases']:
                if case['status'] not in ('planned', 'running', 'refused', told.get(case['number'])):
                    told[case['number']] = case['status']
                    tell(f'  {report.case_line(comparison.record, case)}')
        entry.comparison.on_change = changed
        record = entry.comparison.run(entry.folder)
        return {'state': record['state'], 'step': entry.step, 'kind': entry.kind, 'cases': _case_rows(entry, record)}

    # ---- what came out ----
    def case_rows(self) -> list:
        return [row for entry in self.record['entries'].values() for row in entry['cases']]

    def method_rows(self) -> list:
        """Per kind of step and method: in how many examples it ran, gave the same results and was the fastest, and its
        speed against the model as written (geometric mean and range)."""
        found = {}
        for entry in self.record['entries'].values():
            for case in entry['cases']:
                found.setdefault((entry['kind'], case['method']), []).append(case)
        rows = []
        for (kind, method), cases in found.items():
            ratios = [case['speed_up'] for case in cases if case['same'] and case['speed_up']]
            rows.append({'step': kind, 'method': method, 'examples': len({case['example'] for case in cases}),
                         'done': sum(case['same'] for case in cases),
                         'other_results': sum(case['ended'] and not case['same'] for case in cases),
                         'not_done': sum(not case['ended'] for case in cases), 'fastest': sum(case['fastest'] for case in cases),
                         'speed_up': math.exp(sum(map(math.log, ratios)) / len(ratios)) if ratios else None,
                         'speed_up_low': min(ratios, default=None), 'speed_up_high': max(ratios, default=None)})
        return sorted(rows, key=lambda row: (row['step'], -row['fastest'], -(row['speed_up'] or 0.0)))

    def write(self) -> list:
        """The table of all cases beside SERIES_FILE -> the paths of the files."""
        from ..times_report import tables
        from ..times_report.output import page_table
        from ..viz.curve_viewer import CurvePlot, write_curve_viewer
        cases, methods = self.case_rows(), self.method_rows()
        text = io.StringIO()
        writer = csv.DictWriter(text, CASE_COLUMNS, lineterminator='\n', restval='', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(cases)
        paths = [self.out_dir / name for name in (SERIES_FILE, CSV_FILE, PAGE_FILE)]
        paths[1].write_text(text.getvalue(), encoding='utf-8', newline='')
        if not cases:
            return paths[:2]
        overall = tables.table('Methods over the examples', '', METHOD_COLUMNS, methods)
        single = tables.table('Every case', '', CASE_COLUMNS, cases)
        single['units'] = {'whole_run': 's', 'this_step': 's', 'peak_memory': 'B'}
        write_curve_viewer(paths[2], [
            CurvePlot(overall['title'], page_table(overall, ('fastest', 'done')), notes=[
                'speed_up: time of the model as written / time of the method, the geometric mean over the examples where '
                'the results are the same; low and high: its range. fastest: in so many examples.',
                *([] if self.record['state'] == 'finished' else ['The series was stopped before it was done.'])]),
            CurvePlot(single['title'], page_table(single, ('whole_run', 'this_step')))],
            f'Methods compared over the examples: {self.module}', '')
        return paths

    def lines(self) -> list:
        from ..times_report import tables
        from ..times_report.output import text_table
        rows = [{**row, **{name: None if row[name] is None else f'x {row[name]:.2f}'
                           for name in ('speed_up', 'speed_up_low', 'speed_up_high')}} for row in self.method_rows()]
        if not rows:
            return ['no case has ended']
        return ['speed_up: against the model as written, where the results are the same (geometric mean, lowest, highest)',
                *text_table(tables.table('', '', METHOD_COLUMNS, rows), METHOD_COLUMNS, len(rows))]


def _case_rows(entry, record) -> list:
    fastest = {item['fastest'] for item in (record['conclusion'] or {}).get('sizes', ())}
    rows = []
    for case, shown in zip(record['cases'], report.table(record)):
        reference = None if case['reference'] is None else report.median(record['cases'][case['reference']])
        own = report.median(case)
        method = WRITTEN if case['baseline'] else case['row']
        rows.append({'example': entry.example, 'step': entry.step,
                     'method': f'{method} (other checkout)' if case['code'] == 'checkout' else method,
                     'size': record['sizes'][case['size']]['label'], 'state': case['status'], 'whole_run': own,
                     'this_step': report.median(case, 'box'), 'speed_up': reference / own if reference and own else None,
                     'results': shown['texts'][-1], 'peak_memory': report.peak(case), 'reason': shown['reason'],
                     'same': report.is_same(case), 'ended': case['status'] in ('ok', 'not_converged'),
                     'fastest': case['number'] in fastest})
    return rows
