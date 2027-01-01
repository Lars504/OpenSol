"""Plans and runs a comparison: the model as written and with each choice of one solver box, at every size, one child
process after the other. The record (`Comparison.record`, plain JSON data, written to compare.json after every case)
is all that report.py reads."""
# Baseline: the model as written, always run and run first at every size: every other case is judged against it. A
# choice that is certainly what the model uses is not run twice.
# With a checkout every case runs in that folder's open_sol first and then in this one: the pair is judged.
# The child leads its own process group (Windows: its own process tree): stopping it ends what it started, too.
import atexit
import datetime
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import __version__
from ..core import host_memory, run_times
from ..core.gpu_memory import format_bytes
from ..core.time_estimate import format_seconds
from ..io.model_io import save_model
from ..io.results_io import load_summary, write_json
from ..model.estimates import estimate_model
from ..model.expressions import evaluate_parameters
from ..model.meshing import backend_memory
from ..model.schema import get_registry, solver_backend
from ..model.validate import validate
from ..times_report import history_store
from . import report
from .catalog import box_choices, find_box
from .child import CASE_FILE, RESULT_FILE
from .differences import ARRAYS_FILE, compare_runs
from .targets import Size, assign_choice, mesh_sizes, set_parameters, spec_at

FORMAT, FORMAT_VERSION = 'open_sol.method_compare', 1
PACKAGE_PARENT = Path(__file__).resolve().parents[2]
CHILD_FILE = Path(__file__).resolve().parent / 'child.py'
LOG_FILE = 'log.txt'
DEFAULT_TIMEOUT = 600.0
LONG_CASES, LONG_SECONDS = 12, 600.0   # more is a long series: started only when asked for
SLOW_FACTOR, SLOW_FLOOR = 5.0, 30.0    # a case is stopped at this many times the fastest one, not before the floor [s]
# Ends of a case after which its choice is not run on finer meshes, in words after 'skipped: '. The model as written
# runs on after 'did not converge': without it the others of that size have no reference.
_HOPELESS = {'not_converged': 'did not converge', 'failed': 'failed', 'crashed': 'crashed',
             'out_of_memory': 'out of memory', 'killed': 'was killed', 'timeout': 'over the time limit',
             'slower': 'much slower'}
_POLL_SECONDS = 0.05
_LIVE = set()                          # child processes to end when this process ends


@dataclass
class Settings:
    """What to compare. backends: None = the model's own; choices, precisions: () = all (choices: name patterns);
    repeats: warm runs after the cold one; timeout: seconds of one case, None = none; slow_factor: None = never stop a
    case for being slow; checkout: folder of another open_sol; against: folder of a stored run;
    all_sizes: run a choice also on the finer meshes after one that it did not manage."""
    backends: tuple | None = None
    choices: tuple = ()
    precisions: tuple = ()
    sizes: tuple = (Size(),)
    parameters: dict = field(default_factory=dict)
    repeats: int = 1
    timeout: float | None = DEFAULT_TIMEOUT
    slow_factor: float | None = SLOW_FACTOR
    timing: str = 'basic'
    checkout: str | None = None
    against: str | None = None
    all_sizes: bool = False

    def __post_init__(self):
        if self.repeats < 0:
            raise ValueError(f'the number of repeats must be >= 0, got {self.repeats}')
        if self.timeout is not None and not self.timeout > 0.0:
            raise ValueError(f'the time limit of a case must be > 0 s, got {self.timeout:g}')
        if self.checkout is not None and not (Path(self.checkout) / 'open_sol' / '__init__.py').is_file():
            raise ValueError(f"'{self.checkout}' is no open_sol checkout: it has no open_sol/__init__.py")


class Comparison:
    """One planned comparison: `record` holds the box, the choices and the cases with their estimates; `run` does it.
    ValueError for a model that cannot run or a box / choice it does not have. on_change(comparison) is called after
    every change of the record; command(case_file) -> argv replaces the child (tests); disturbed() tells whether
    something else computes at this moment (a case it is true for is marked); ask_device: catalog.box_choices; model_file:
    the file of the model, under which the run history keeps the last run of every case (None: it keeps none)."""

    def __init__(self, spec, step, settings=None, registry=None, model_name='model', on_change=None, command=None,
                 disturbed=None, ask_device=True, model_file=None):
        self.settings = settings = settings or Settings()
        self.registry = registry = registry or get_registry()
        self.on_change, self._command, self._disturbed = on_change, command or _child_command, disturbed
        self.model_file = model_file
        self._specs = {}       # case number -> ModelSpec
        self._process = None
        self.spec = spec = spec_at(spec, Size())
        set_parameters(spec, settings.parameters)
        self.box = box = find_box(spec, registry, step)
        choices, not_offered = box_choices(spec, registry, box, settings.backends, ask_device=ask_device)
        chosen, left_out = _selected(choices, settings)
        backends = settings.backends or (solver_backend(spec),)
        self.record = {
            'format': FORMAT, 'version': FORMAT_VERSION, 'created': _now(), 'state': 'planned', 'message': '',
            'open_sol_version': __version__, 'machine': machine_info(),
            'model': {'name': model_name, 'title': spec.title or '', 'study': spec.study.type,
                      'physics': box.physics, 'physics_type': spec.physics_by_name(box.physics).type},
            'step': {'key': box.key, 'title': box.title, 'role': box.role, 'in_use': box.in_use,
                     'in_use_text': box.in_use_text, 'automatic': box.automatic, 'size_decides': box.size_decides},
            'settings': {'backends': list(backends), 'choices': list(settings.choices),
                         'precisions': list(settings.precisions), 'sizes': [size.label for size in settings.sizes],
                         'parameters': dict(settings.parameters), 'repeats': settings.repeats,
                         'timeout': settings.timeout, 'slow_factor': settings.slow_factor, 'timing': settings.timing,
                         'checkout': settings.checkout, 'against': settings.against,
                         'all_sizes': settings.all_sizes},
            'choices': [_choice_record(choice, reason) for choice, reason in
                        [(choice, choice.reason) for choice in chosen] + left_out],
            'not_offered': not_offered, 'sizes': [], 'cases': [], 'stored': None, 'conclusion': None}
        self._add_cases([choice for choice in chosen if not choice.reason])
        if settings.against is not None:
            self.record['stored'] = stored_run(settings.against, spec, registry)

    # ---- plan ----
    def _add_cases(self, choices):
        """The cases of every size with their estimates; what the model checks refuse is recorded and not run."""
        for index, size in enumerate(self.settings.sizes):
            base = spec_at(self.spec, size)
            estimates = estimate_model(base, self.registry)
            errors = _errors(base, self.registry, estimates)
            if errors:
                raise ValueError(f'the model cannot run ({size.label}): ' + '; '.join(errors))
            self.record['sizes'].append({'label': size.label, 'kind': size.kind, 'value': size.value,
                                         'name': size.name, 'cells': None, 'elements': None, 'from_finest': None})
            self._check_refined(size, estimates)
            self._add_case(index, None, base, estimates)
            for choice in choices:
                if choice.in_use and not self.box.size_decides:
                    continue
                spec = spec_at(base, Size())
                assign_choice(spec, self.box, choice)
                own = (estimate_model(spec, self.registry, meshes=estimates.estimated_meshes())
                       if choice.backend == solver_backend(base) else estimate_model(spec, self.registry))
                self._add_case(index, choice, spec, own)

    def _check_refined(self, size, estimates):
        """A refined mesh must have more cells: a size that nothing scales would compare one mesh with itself."""
        counts = [mesh.n_cells for mesh in estimates.estimated_meshes().values()]
        if size.kind == 'refine' and size.value > 1.0:
            written = [mesh.n_cells for mesh in
                       estimate_model(self.spec, self.registry, memory=False).estimated_meshes().values()]
            if counts == written:
                raise ValueError(f'dividing the mesh sizes by {size.value:g} changes no mesh of this model: compare '
                                 'over a parameter instead (--scan)')

    def _add_case(self, size_index, choice, spec, estimates):
        refused = '' if choice is None else '; '.join(_errors(spec, self.registry, estimates))
        for code in ('checkout', 'this') if self.settings.checkout else ('this',):
            number = len(self.record['cases'])
            if not self.settings.checkout:   # judged against the model as written, at the same size
                reference = None if choice is None else next(case['number'] for case in self.record['cases']
                                                             if case['size'] == size_index and case['baseline'])
            else:                            # against the same model in the other checkout, the case before
                reference = None if code == 'checkout' else number - 1
            self._specs[number] = spec
            self.record['cases'].append({
                'number': number, 'size': size_index, 'code': code, 'baseline': choice is None,
                'row': self._row(choice), 'choice': None if choice is None else choice.row,
                'text': self.box.in_use_text if choice is None else choice.text,
                'backend': solver_backend(spec), 'reference': reference,
                'status': 'refused' if refused else 'planned', 'reason': refused,
                'estimate': estimate_record(spec, estimates, self.settings.repeats), 'folder': '', 'seconds': None,
                'runs': [], 'times': {}, 'memory': None, 'card_peak_bytes': None, 'cells': None, 'elements': None,
                'solvers': None,
                'steps': {}, 'difference': None, 'residual': None,
                'disturbed': False, 'remark': ''})

    def _row(self, choice):
        if choice is not None:
            return choice.row
        return ('as written' if self.box.size_decides else f'{self.box.in_use} (in use)')

    @property
    def planned(self) -> list:
        return [case for case in self.record['cases'] if case['status'] == 'planned']

    def estimated_seconds(self):
        """Sum of the estimates of the planned cases, None when one has none."""
        seconds = [case['estimate']['seconds'] for case in self.planned]
        return None if not seconds or any(value is None for value in seconds) else sum(seconds)

    def long_reason(self) -> str:
        """Why this is a long series, which starts only when the user has agreed to it; '' when it is not."""
        if len(self.planned) > LONG_CASES:
            return f'more than {LONG_CASES} cases'
        if (self.estimated_seconds() or 0.0) > LONG_SECONDS:
            return f'more than {format_seconds(LONG_SECONDS)} by the estimate'
        return ''

    # ---- run ----
    def run(self, out_dir, cancel=None) -> dict:
        """Run the planned cases into out_dir/cases; the report files are up to date after every case, also when this
        raises (KeyboardInterrupt). cancel: threading.Event that stops the running child and the rest."""
        cancel = cancel or threading.Event()
        self.out_dir = Path(out_dir)
        cases_dir = self.out_dir / 'cases'
        if cases_dir.exists():   # an earlier comparison here: its cases must not mix with these
            if not (self.out_dir / report.JSON_FILE).is_file():
                raise ValueError(f'{cases_dir} exists and is of no comparison: choose another folder')
            shutil.rmtree(cases_dir)
        cases_dir.mkdir(parents=True)
        self.record['state'] = 'running'
        self._changed()
        state, message = 'finished', ''
        try:
            for case in self.planned:
                if cancel.is_set():
                    break
                self._run_case(case, cancel)
            if cancel.is_set():
                state = 'cancelled'
            self._compare_sizes()
        except KeyboardInterrupt:
            state = 'cancelled'
            raise
        except BaseException as error:
            state, message = 'failed', f'{type(error).__name__}: {error}'
            raise
        finally:
            for case in self.record['cases']:
                if case['status'] in ('planned', 'running'):
                    case.update(status='cancelled')
            for arrays in cases_dir.glob(f'*/run_1/{ARRAYS_FILE}'):   # compared: only the summaries are kept
                arrays.unlink()
            self.record.update(state=state, message=message, finished=_now())
            self._changed()
        return self.record

    def _changed(self):
        self.record['conclusion'] = report.conclusion(self.record)
        report.write_report(self.out_dir, self.record)
        if self.on_change is not None:
            self.on_change(self)

    def _run_case(self, case, cancel):
        skip = self._skip_reason(case)
        if skip:
            case.update(status='skipped', reason=skip)
            self._changed()
            return
        folder = self.out_dir / 'cases' / f"{case['number']:02d}_{file_name(case['row'])}"
        if case['code'] == 'checkout':
            folder = folder.with_name(folder.name + '_checkout')
        folder.mkdir(parents=True)
        save_model(self._specs[case['number']], folder / 'model.json')
        code_folder = self.settings.checkout if case['code'] == 'checkout' else PACKAGE_PARENT
        write_json(folder / CASE_FILE, {
            'model': str(folder.resolve() / 'model.json'), 'code_folder': str(Path(code_folder).resolve()),
            'source_folder': os.path.abspath(self.spec.source_folder) if self.spec.source_folder else '',
            'backend': case['backend'], 'runs': 1 + self.settings.repeats, 'timing': self.settings.timing,
            'parent_pid': os.getpid()})
        case.update(status='running', folder=f'cases/{folder.name}', started=_now())
        self._changed()
        limit, slow = self._time_limit(case)
        ended = self._child(folder, limit, cancel, foreign=case['code'] == 'checkout')
        case.update(seconds=ended['seconds'], disturbed=ended['disturbed'])
        self._read_result(case, folder, ended, limit, slow)
        self._compare(case)
        self._changed()

    def _skip_reason(self, case):
        needed, free = case['estimate']['host_bytes'], host_memory.available_bytes()
        if needed is not None and free is not None and needed > free:
            return f'needs {format_bytes(needed)} of memory, {format_bytes(free)} are free'
        sizes = self.record['sizes']
        if self.settings.all_sizes or sizes[case['size']]['kind'] == 'scan':   # its values need not be sizes
            return ''
        for other in self.record['cases']:   # the sizes are in the order of refinement
            if ((other['row'], other['code']) == (case['row'], case['code']) and other['size'] < case['size']
                    and other['status'] in _HOPELESS and not (case['baseline'] and other['status'] == 'not_converged')):
                return f"{_HOPELESS[other['status']]} at x{sizes[other['size']]['value'] or 1.0:g}"
        return ''

    def _time_limit(self, case):
        """(seconds or None, whether it is the limit of a slow case)."""
        limit, done = self.settings.timeout, [other['seconds'] for other in self.record['cases']
                                              if other['size'] == case['size'] and other['status'] == 'ok']
        if case['reference'] is None or not done or self.settings.slow_factor is None:
            return limit, False
        slow = max(self.settings.slow_factor * min(done), SLOW_FLOOR)
        return (slow, True) if limit is None or slow < limit else (limit, False)

    def _child(self, folder, limit, cancel, foreign) -> dict:
        """Run one child to its end, the limit or the cancel -> {'returncode', 'seconds', 'ended_by', 'peak_bytes',
        'disturbed'}."""
        started = time.perf_counter()
        ended_by, peak, disturbed = '', 0, False
        with open(folder / LOG_FILE, 'wb') as log:
            process = subprocess.Popen(self._command(folder / CASE_FILE), stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, env=child_environment(foreign), **own_group())
            self._process = process
            _LIVE.add(process)
            try:
                while process.poll() is None:
                    peak = max(peak, _peak_bytes(process.pid) or 0)
                    disturbed = disturbed or self._disturbed is not None and self._disturbed()
                    if cancel.wait(_POLL_SECONDS):
                        ended_by = 'cancel'
                    elif limit is not None and time.perf_counter() - started > limit:
                        ended_by = 'limit'
                    if ended_by:
                        break
            finally:   # also on KeyboardInterrupt
                stop_process(process)
                _LIVE.discard(process)
                self._process = None
        return {'returncode': process.returncode, 'seconds': time.perf_counter() - started, 'ended_by': ended_by,
                'peak_bytes': peak, 'disturbed': disturbed}

    def _read_result(self, case, folder, ended, limit, slow):
        """Status, times, memory of a case from the files its child left."""
        from ..app_state.run_compare import card_peak
        result_path = folder / RESULT_FILE
        result = json.loads(result_path.read_text(encoding='utf-8')) if result_path.is_file() else {}
        summaries = []
        for run in result.get('runs') or ():
            summary = load_summary(folder / run['folder'])
            summaries.append(summary)
            case['runs'].append(report.run_record(run, summary, self.box.key))
        case['times'] = report.summarise(case['runs'])
        case['code_version'] = result.get('code')
        case['memory'] = report.memory_record(result.get('runs') or (), ended['peak_bytes'])
        status, reason = _status(result, summaries, ended, limit, slow, folder)
        case.update(status=status, reason=reason)
        if summaries:
            first, last = summaries[0], summaries[-1]
            card_peaks = [card_peak(summary) for summary in (last, first)] if case['backend'] == 'gpu' else []
            case.update(mesh_sizes(first), solvers=report.solver_record(first, self.box),
                        card_peak_bytes=next((value for value in card_peaks if value is not None), None),
                        steps=report.steps_of(last),
                        residual=(result['runs'][0].get('residuals') or {}).get(self.box.key))
            case['remark'] = report.unused_library(case['solvers'])
            size = self.record['sizes'][case['size']]
            size.update({name: size[name] or case[name] for name in ('cells', 'elements')})
            machine = (first.get('run_times') or {}).get('machine')
            if machine:
                self.record['machine'].update({name: value for name, value in machine.items() if value is not None})
        self._keep_history(case, summaries, ended)
        if case['baseline'] and case['code'] == 'this' and self.box.size_decides and case['solvers']:
            case['ran_as'] = report.library_of(case['solvers'])

    def _keep_history(self, case, summaries, ended):
        """One run of the case in the run history: the last one, the other warm runs as its repeats; how it ended when
        none did. None of a case that the user stopped, or that ran while something else computed."""
        if self.model_file is None or case['disturbed'] or case['status'] == 'cancelled':
            return
        spec = self._specs[case['number']]
        types = {item.name: item.type for item in spec.physics}
        code_folder = self.settings.checkout if case['code'] == 'checkout' else None
        times = [summary['run_times'] for summary in summaries if summary.get('run_times')]
        try:
            source = history_store.origin(spec, self.model_file)
            if times:
                last = {**summaries[-1], 'run_times': {**times[-1], 'repeats': [
                    run_times.repeat_record(entry, cold=False) for entry in times[1:-1]]}}
                history_store.add_run(source, last, types, 'compare', code_folder, warm=len(times) > 1)
            else:
                status = 'timeout' if case['status'] == 'slower' else case['status']
                history_store.add_stopped(source, status, ended['seconds'], case['backend'], types, 'compare',
                                          spec.study.type, ended['peak_bytes'] or None, code_folder=code_folder)
        except Exception as error:   # of no use to end hours of measuring
            case['remark'] = '; '.join(filter(None, (case['remark'], f'not in the run history: {error}')))

    def _compare(self, case):
        """The difference of the results against the reference case, on the arrays of their first runs."""
        reference = None if case['reference'] is None else self.record['cases'][case['reference']]
        if reference is not None and all(item['runs'] and item['status'] in ('ok', 'not_converged', 'slower', 'timeout')
                                         for item in (case, reference)):
            folders = [self.out_dir / item['folder'] / 'run_1' for item in (case, reference)]
            case['difference'] = compare_runs(folders[0], load_summary(folders[0]), folders[1],
                                              load_summary(folders[1]), same_mesh=True)
        # the arrays only a later case can still need: those of the reference of this size
        needed = {item['reference'] for item in self.record['cases'] if item['status'] == 'planned'}
        for item in self.record['cases']:
            if item['folder'] and item['number'] not in needed:
                (self.out_dir / item['folder'] / 'run_1' / ARRAYS_FILE).unlink(missing_ok=True)


    def _compare_sizes(self):
        """How far the results of the model as written are from those on its finest mesh: the error a choice is to be
        weighed against."""
        baselines = [case for case in self.record['cases'] if case['baseline'] and case['code'] == 'this'
                     and case['status'] in ('ok', 'not_converged')]
        if len(baselines) < 2 or any(size['kind'] == 'scan' for size in self.record['sizes']):
            return
        finest = self.out_dir / baselines[-1]['folder'] / 'run_1'
        for case in baselines[:-1]:
            folder = self.out_dir / case['folder'] / 'run_1'
            self.record['sizes'][case['size']]['from_finest'] = compare_runs(
                folder, load_summary(folder), finest, load_summary(finest), same_mesh=False)


# ---- plan helpers ----
def _selected(choices, settings):
    """(choices to compare, [(choice, why it is left out)]); ValueError when a pattern matches none."""
    for pattern in settings.choices:
        if not any(matches(choice, pattern) for choice in choices):
            raise ValueError(f"no choice of this step matches '{pattern}'; it has: "
                             + ', '.join(choice.row for choice in choices))
    chosen, left_out = [], []
    for choice in choices:
        if settings.choices and not any(matches(choice, pattern) for pattern in settings.choices):
            left_out.append((choice, 'not asked for'))
        elif choice.on_request and not settings.choices:
            left_out.append((choice, 'compared when it is named'))
        elif settings.precisions and choice.precision not in settings.precisions:
            left_out.append((choice, f'computes in {choice.precision} precision'))
        elif settings.checkout and not settings.choices:
            left_out.append((choice, 'two versions are compared with the model as written unless choices are named'))
        else:
            chosen.append(choice)
    return chosen, left_out


def matches(choice, pattern) -> bool:
    """Whether a name pattern means a choice: its label on every backend, or with ' @cpu' / ' @gpu' on one."""
    return any(fnmatch.fnmatchcase(name, pattern) for name in (choice.label, f'{choice.label} @{choice.backend}'))


def _choice_record(choice, reason) -> dict:
    return {'row': choice.row, 'label': choice.label, 'text': choice.text, 'backend': choice.backend,
            'precision': choice.precision, 'solver_type': choice.solver_type, 'settings': dict(choice.settings),
            'in_use': choice.in_use, 'reason': reason}


def _errors(spec, registry, estimates) -> list:
    return [issue.message for issue in validate(spec, registry, estimates=estimates) if issue.level == 'error']


def estimate_record(spec, estimates, repeats) -> dict:
    """{'seconds' of the whole case (None without a machine profile), 'host_bytes' (None: not estimated)}."""
    memory = None if estimates.memory is None else int(backend_memory(spec, estimates.memory).host)
    study, (overheads, error) = estimates.study_time().estimate, estimates.study_overheads()
    if study is None or error is not None:
        return {'seconds': None, 'host_bytes': memory}
    seconds = study.seconds_guess + sum(part.seconds_guess for part in overheads.values())
    return {'seconds': seconds * (1 + repeats), 'host_bytes': memory}


def stored_run(folder, spec, registry) -> dict:
    """The run of a results folder or the model as written of an earlier comparison's (--against) as a line beside the
    cases: its times, its solvers, what its model has set differently, and ('cases') the times of the other methods of
    that comparison. ValueError when it has no times."""
    from ..app_state.run_compare import model_differences
    from ..io.model_io import load_model
    earlier = _earlier_comparison(folder)
    case = None if earlier is None else _written_case(earlier, folder)
    if case is None:
        summary, model_file = load_summary(folder), Path(folder) / 'model.json'
        own = {'run': report.run_record({'status': summary.get('status'), 'cold': True}, summary, ''),
               'steps': report.steps_of(summary), 'backend': (summary.get('run_times') or {}).get('backend'),
               'derived': summary.get('derived') or {}, 'cases': []}
    else:
        model_file = Path(folder) / case['folder'] / 'model.json'
        own = {'run': {**case['runs'][-1], 'total': report.median(case)}, 'steps': case['steps'],
               'backend': case['backend'], 'derived': {}, 'cases': _earlier_cases(earlier)}
    other = load_model(model_file) if model_file.is_file() else None
    notes = []
    if other is None:
        notes.append('the folder has no model.json: whether it is the same model is not known')
    else:
        for section in model_differences([other, spec], registry, [evaluate_parameters(item.parameters, errors={})
                                                                   for item in (other, spec)]):
            notes += [f"{row['item']}, {row['setting']}: {row['texts'][0]} there, {row['texts'][1]} here"
                      for row in section['rows']]
    return {'folder': str(folder), **own, 'model_differences': notes}


def _earlier_comparison(folder) -> dict | None:
    """The record in a folder of `compare`, None for another folder."""
    path = Path(folder) / report.JSON_FILE
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding='utf-8'))
    if record.get('format') != FORMAT or record.get('version') != FORMAT_VERSION:
        raise ValueError(f'{path} is no comparison this version can read (format {record.get("format")!r}, version '
                         f'{record.get("version")!r})')
    return record


def _written_case(record, folder) -> dict:
    """The model as written of an earlier comparison, at the first size it ran at."""
    for case in record['cases']:
        if case['baseline'] and case['code'] == 'this' and report.median(case) is not None:
            return case
    raise ValueError(f'the model as written has no time in the comparison {folder}')


def _earlier_cases(record) -> list:
    """[{'name', 'step', 'total', 'box' (seconds of that comparison's step)}] of the cases that had a time."""
    return [{'name': report.case_name(record, case), 'step': record['step']['key'], 'total': report.median(case),
             'box': report.median(case, 'box')} for case in record['cases'] if report.median(case) is not None]


def largest_box(folder, boxes):
    """The box of the model that took most of a stored run (an earlier comparison: of its model as written), None when
    that run timed none of them."""
    earlier = _earlier_comparison(folder)
    steps = report.steps_of(load_summary(folder)) if earlier is None else _written_case(earlier, folder)['steps']
    return max((box for box in boxes if box.key in steps), key=lambda box: steps[box.key]['seconds'], default=None)


def machine_info() -> dict:
    """The machine as this process knows it; the runs add the processor, the graphics card and the threads."""
    import platform
    return {'platform': platform.platform(), 'cpu': platform.processor() or platform.machine(),
            'logical_cores': os.cpu_count(), 'ram_bytes': host_memory.total_bytes(),
            'ram_available_bytes': host_memory.available_bytes()}


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec='seconds')


def file_name(text) -> str:
    return re.sub(r'[^A-Za-z0-9_.=-]+', '_', text).strip('_.')


# ---- child process ----
def _child_command(case_file) -> list:
    return [sys.executable, str(CHILD_FILE), str(Path(case_file).resolve())]


def child_environment(foreign=False) -> dict:
    """foreign: the child computes with another checkout, in which it must leave nothing."""
    return {**os.environ, 'OPEN_SOL_RUN_HISTORY': 'off',   # the runner records the runs
            **output_environment(),
            **({'PYTHONDONTWRITEBYTECODE': '1'} if foreign else {})}


def output_environment() -> dict:
    return {'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'}


def own_group() -> dict:
    if sys.platform == 'win32':
        return {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {'start_new_session': True}


def stop_process(process) -> None:
    """End a child and everything it started; returns when it is gone. Nothing for one that has ended by itself."""
    if process.poll() is not None:
        return
    if sys.platform == 'win32':   # a venv's python.exe is a launcher: the interpreter is its child
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(process.pid)], capture_output=True, check=False,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        if process.poll() is None:
            process.kill()
    else:
        import signal
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:   # it has just ended
            pass
    process.wait()


@atexit.register
def _stop_live() -> None:
    for process in list(_LIVE):
        stop_process(process)


def _peak_bytes(pid):
    """Peak resident memory of a running process on Linux, None elsewhere: known even when it is killed."""
    try:
        with open(f'/proc/{pid}/status', encoding='ascii', errors='replace') as handle:
            for line in handle:
                if line.startswith('VmHWM:'):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _status(result, summaries, ended, limit, slow, folder) -> tuple:
    """(status, reason) of a finished child."""
    done = f"after {len(summaries)} finished run{'s' if len(summaries) != 1 else ''}"
    if ended['ended_by'] == 'cancel':
        return 'cancelled', f'stopped {done}'
    if ended['ended_by'] == 'limit' and slow:
        return 'slower', f'stopped {done} at {format_seconds(limit)}: much slower than the fastest'
    if ended['ended_by'] == 'limit':
        return 'timeout', f'stopped {done} at the time limit of {format_seconds(limit)}'
    if result.get('status') == 'out_of_memory':
        return 'out_of_memory', result['reason']
    if result.get('status') == 'error':
        return 'failed', result['reason']
    code = ended['returncode']
    if code or result.get('status') != 'done':
        if result.get('status') != 'done' and code < 0:
            return 'killed', (f'ended by signal {-code}'
                              + (' (usually the system, out of memory)' if code == -9 else '')
                              + f' {done}')
        if result.get('status') != 'done':
            text = f'0x{code & 0xffffffff:08X}' if code > 255 else str(code)
            return 'crashed', f'ended with code {text} {done}: {log_tail(folder / LOG_FILE)}'
    last = summaries[-1]
    if last.get('status') != 'completed':
        text = ' '.join((last.get('message') or '; '.join(last.get('errors') or ()) or last['status']).split())
        if last.get('memory_shortage') or 'MemoryError' in (last.get('traceback') or '') or 'MemoryError' in text:
            return 'out_of_memory', text
        return 'failed', text
    trouble = report.unconverged(last)
    return ('not_converged', trouble) if trouble else ('ok', '')


def log_tail(path, lines=3) -> str:
    try:
        text = Path(path).read_text(encoding='utf-8', errors='replace').strip()
    except OSError:
        return ''
    return ' | '.join(text.splitlines()[-lines:])[-600:]
