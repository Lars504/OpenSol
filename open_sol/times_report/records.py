"""The times of the runs of a self-test: selftest_times.jsonl in the report folder, one JSON line per run, written as soon
as the test of the run ends (a program that dies hours later leaves what it measured).

A line has 'kind':
    session   one call of selftest: {session (its name, the start time), format, version, commit, uncommitted, machine {cpu, gpu,
              threads}, environment (versions of the packages), subset, timing, profiles [{backend, date, quick,
              outdated}] (the machine profiles the estimates were priced on)}
    run       one run: {session, key ('selftest/<case>[/<variant>]/<run>' | 'example/<path>'), group, name, variant, run,
              measured (time), position (how many runs this process did before it), status, test_status, folder, model,
              record (run_record)}
    test      a case or example that ended: {session, name, group, status, seconds, run_seconds}: the rest is its check
    end       {session, reused [names that were not run: their lines are those of an earlier session], messages}
A later line with the same key does not replace an earlier one: the file is the history (the last HISTORY of a key stay).
"""
import json
import math
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import __version__
from ..core import run_times
from ..core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.shared_file import exclusive_lock, partial_path, retry_on_windows_sharing
from ..io.results_io import json_safe

FILE_NAME = 'selftest_times.jsonl'
FORMAT_VERSION = 1       # of the lines; a session says its own
SELFTEST, EXAMPLE, RUN = 'selftest', 'example', 'run'   # groups; run: of a results folder that no self-test wrote
HISTORY = 5              # measurements of a run that stay in the file
FUNCTION_ROWS = 10       # of a function table (level 'functions'); summary.json of the run folder has all
SMALL_PHASES = 'small phases'   # sum of the phases of a step below SMALL_SHARE of the wall time of the run
SMALL_SHARE = 0.002
_DIGITS = 5              # of a stored number: far below the noise of a time
_SOLVER_PATH = re.compile(r'^solvers / (.+?) / (?:roles / (.+?) / )?counters / (.+)$')   # time_check group of a timer
# keys of a run_times record that run_record takes over in its own words; any other key passes through
_TAKEN = {'version', 'level', 'backend', 'wall_seconds', 'not_covered_seconds', 'parts', 'steps', 'passes', 'memory',
          'machine', 'first_call', 'functions', 'repeats'}


# ---- one run ----
def run_record(summary, physics_types=None) -> dict:
    """The compact record of a run from its summary (physics_types: {physics: type name}); ValueError without
    run_times.

    level, backend, study, wall_seconds, not_covered_seconds, parts {build | study | output: seconds}, first_call
    {imports_seconds, graph_captures}, cells, elements, ticks, tick_unit, passes (how often a sweep, a refinement or
    sectors repeated the study), dimensions, physics {name: {type, mesh, cells, elements}}, memory {baseline_bytes, peak_bytes,
    method, device_peak_bytes (the largest of a step)},
    steps {key: {seconds, phases {name: {calls, seconds, clock, ...}}, device_peak_bytes}},
    solvers {key of the step: {type, backend, precision, assigned (a node of the model, else Automatic), settings,
    counters}},
    estimate None (no machine profile) or {profile, study_seconds, predicted_seconds, not_estimated,
    groups [{step, timer, unknowns, entries, runs, measured_seconds, estimated_seconds (at the measured counts),
    items [{label, unit, count_kind, predicted_count, measured_count, estimated_seconds, dearest_price}]}]}: what one
    timer of the program measured beside the priced items it covers, apart for every size of the system.
    None and zero values of optional keys are left out; other keys of run_times pass through."""
    times = summary.get('run_times')
    if not times:
        raise ValueError('the summary has no run_times: the run never started, or an earlier version wrote it')
    memory, meshes = times.get('memory') or {}, summary.get('meshes') or []
    small = SMALL_SHARE * times['wall_seconds']
    steps = {key: {**{name: value for name, value in entry.items() if name != 'phases'},
                   **_given((memory.get('steps') or {}).get(key) or {}), 'phases': _phases(key, entry['phases'], small)}
             for key, entry in times['steps'].items()}
    peaks = [entry['device_peak_bytes'] for entry in steps.values() if entry.get('device_peak_bytes')]
    record = {'level': times['level'], 'backend': times.get('backend'),
              'study': (summary.get('model') or {}).get('study_type'), 'wall_seconds': times['wall_seconds'],
              'not_covered_seconds': times['not_covered_seconds'],
              'parts': {name: part['seconds'] for name, part in times['parts'].items()},
              'first_call': _given(times.get('first_call') or {}),
              'dimensions': _dimensions(meshes), 'cells': (summary.get('build') or {}).get('n_cells'),
              'elements': sum(mesh.get('elements') or 0 for mesh in meshes) or None,
              'ticks': summary.get('ticks'), 'tick_unit': summary.get('tick_unit'),
              'passes': sum(entry['runs'] for entry in times.get('passes') or ()),
              'physics': _physics(meshes, physics_types or {}),
              'memory': {**_given(memory.get('host') or {}), **_given({'device_peak_bytes': max(peaks, default=None)})},
              'steps': steps, 'solvers': _solvers(summary.get('solvers') or {}),
              'estimate': _estimate(summary.get('time_check'))}
    if times.get('functions'):
        record['functions'] = {key: {**table, **{name: table[name][:FUNCTION_ROWS] for name in ('rows', 'syncs')
                                                 if name in table}} for key, table in times['functions'].items()}
    record.update({key: value for key, value in times.items() if key not in _TAKEN and value})
    return _rounded(json_safe(record))


def _phases(key, phases, small) -> dict:
    """The phases of a step; those under `small` seconds as one (never the first imports: they are told apart). The
    boxes of the build do nothing but build: their build_seconds say nothing."""
    found, rest = {}, {}
    building = key.startswith(('mesh:', 'materials:', 'physics:')) or key == run_times.MODEL_STEP
    for name, phase in phases.items():
        phase = {key: value for key, value in _given(phase).items() if not (building and key == 'build_seconds')}
        if phase['seconds'] >= small or name == run_times.LOADING_PHASE:
            found[name] = phase
            continue
        for word in ('calls', 'seconds', 'build_seconds'):
            if phase.get(word):
                rest[word] = rest.get(word, 0) + phase[word]
        rest['clock'] = max(rest.get('clock', 'exact'), phase['clock'], key=run_times.CLOCKS.index)
    if rest.get('seconds'):
        found[SMALL_PHASES] = rest
    return found


def _given(values) -> dict:
    return {key: value for key, value in values.items() if value is not None and value != 0.0 or key == 'seconds'}


def _physics(meshes, types) -> dict:
    found = {name: {'type': type_name} for name, type_name in types.items()}
    for mesh in meshes:
        for name in mesh.get('physics') or ():
            found.setdefault(name, {'type': None}).update(
                _given({'mesh': mesh.get('kind'), 'cells': mesh.get('cells'), 'elements': mesh.get('elements')}))
    return found


def _dimensions(meshes):
    """1, 2 or 3 by the mesh with the most cells: the axes of a grid with more than one cell; None: not told."""
    if not meshes:
        return None
    mesh = max(meshes, key=lambda mesh: mesh.get('cells') or 0)
    if mesh.get('shape'):
        return max(sum(1 for count in mesh['shape'] if count > 1), 1)
    return {TRIANGLE_MESH: 2, TETRAHEDRON_MESH: 3}.get(mesh.get('kind'))


def _solvers(solvers) -> dict:
    """The solver records of a summary by the step of the solve flow; the counters of a physics itself at its work."""
    found = {}
    for physics, entry in solvers.items():
        for role, solver in (entry.get('roles') or {}).items():
            found[run_times.solver_step(physics, role)] = {
                'type': solver['type'], 'backend': solver['backend'], 'precision': solver['precision'],
                'assigned': solver['solver'] is not None, 'settings': solver['settings'],
                'counters': _counters(solver.get('counters') or {})}
        counters = _counters(entry.get('counters') or {})
        if counters:
            found[run_times.work_step(physics)] = {'counters': counters}
    return found


def _counters(counters) -> dict:
    """The counters that are not 0, one level flat (a two-level method keeps those of its coarse solver)."""
    flat = {}
    for name, value in counters.items():
        if isinstance(value, dict):
            flat.update({f'{name}_{inner}': inner_value for inner, inner_value in value.items()})
        else:
            flat[name] = value
    return {name: value for name, value in flat.items() if value and not isinstance(value, (dict, list, tuple))}


def _estimate(check):
    """The time_check of a summary with its items under the timer that covers them, one entry per timer and size."""
    if not check:
        return None
    items = {}
    for item in check['items']:
        items.setdefault((item['group'], item['label']), item)
    groups = {}
    for run in check.get('runs') or ({'label': None, 'groups': check['groups']},):
        prefix = '' if run['label'] is None else f"{run['label']}: "
        for group in run['groups']:
            found = [(label, items[(group['group'], prefix + label)]) for label in group['items']]
            sizes = [(item['unknowns'], item['entries']) for _label, item in found if item.get('unknowns')]
            unknowns, entries = max(sizes, default=(None, None), key=lambda size: size[0])
            entry = groups.setdefault((group['group'], unknowns), {
                'step': None, 'timer': None, 'unknowns': unknowns, 'entries': entries, 'runs': 0,
                'measured_seconds': None, 'estimated_seconds': 0.0, 'items': {}})
            path = _SOLVER_PATH.match(group['group'])
            if path is not None:
                physics, role, timer = path.groups()
                entry.update(step=run_times.work_step(physics) if role is None else run_times.solver_step(physics, role),
                             timer=timer)
            entry['runs'] += 1
            entry['estimated_seconds'] += group['estimated_seconds']
            if group['measured_seconds'] is not None:
                entry['measured_seconds'] = (entry['measured_seconds'] or 0.0) + group['measured_seconds']
            for label, item in found:
                _add_item(entry['items'].setdefault(label, {
                    'label': label, 'unit': item['unit'], 'count_kind': item['count_kind'], 'predicted_count': 0.0,
                    'measured_count': 0.0, 'estimated_seconds': 0.0, 'dearest_price': item.get('dearest_price')}), item)
    return {'profile': check['profile'], 'study_seconds': check['study_seconds'],
            'predicted_seconds': check['predicted_seconds'], 'not_estimated': check['not_estimated'],
            'groups': [{**group, 'items': list(group['items'].values())} for group in groups.values()]}


def _add_item(entry, item):
    count = item['measured_count']
    entry['predicted_count'] += item['predicted_count']
    entry['measured_count'] = None if count is None or entry['measured_count'] is None else (
        entry['measured_count'] + count)
    entry['estimated_seconds'] += ((item['predicted_count'] if count is None else count)
                                   * (item['predicted_seconds_per_unit'] or 0.0))


def _rounded(value):
    if isinstance(value, dict):
        return {key: _rounded(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [_rounded(inner) for inner in value]
    if isinstance(value, float) and math.isfinite(value):
        value = float(f'{value:.{_DIGITS}g}')
        return int(value) if value.is_integer() and abs(value) < 1e15 else value
    return value


# ---- the file ----
class TimesLog:
    """Writes the lines of one selftest call. `add` takes the records its runs left under 'times' and appends them at
    once; what fails there is kept in `problems` (said at the end, never the end of a run of hours)."""

    def __init__(self, folder, subset, timing, gpu, environment):
        self.path = Path(folder) / FILE_NAME
        now = time.time()
        self.session = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now)) + f'.{int(now % 1 * 1000):03d}'
        self.problems = []
        self.runs = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._append([{'kind': 'session', 'session': self.session, 'format': FORMAT_VERSION, 'version': __version__, **code_state(),
                       'machine': _machine(gpu), 'environment': environment, 'subset': subset, 'timing': timing,
                       'profiles': _profiles(gpu)}])

    def add(self, group, name, record, runs):
        """The ended test `record` with its runs [(variant or None, run name, model file, run entry)]: takes 'times' out
        of the entries."""
        lines, run_seconds = [], 0.0
        for variant, run_name, model, entry in runs:
            if 'times' not in entry:   # skipped, or it raised before the clock started
                continue
            times, problem = entry.pop('times'), entry.pop('times_problem', None)
            run_seconds += entry['wall_time']
            if problem is not None:
                self.problems.append(f'{name} {run_name or ""}: {problem}')
                continue
            parts = (name, variant, run_name)
            lines.append({'kind': 'run', 'session': self.session, 'key': '/'.join([group, *filter(None, parts)]),
                          'group': group, 'name': name, 'variant': variant, 'run': run_name,
                          'measured': time.strftime('%Y-%m-%d %H:%M:%S'), 'position': self.runs,
                          'status': entry.get('run_status') or entry['status'], 'test_status': record['status'],
                          'folder': entry.get('out_dir'), 'model': model, 'record': times})
            self.runs += 1
        lines.append({'kind': 'test', 'session': self.session, 'name': name, 'group': group,
                      'status': record['status'], 'seconds': _rounded(record['wall_time']),
                      'run_seconds': _rounded(run_seconds)})
        try:
            self._append(lines)
        except OSError as exc:
            self.problems.append(f'{name}: {exc}')

    def end(self, reused, all_ran) -> list:
        """The last line, then the file without the measurements that are older than HISTORY of their run; what the
        reader must know, one text each."""
        messages = [f'times not kept: {problem}' for problem in self.problems]
        if not all_ran:
            messages.append('the self-test was interrupted: the times of its finished tests are kept')
        try:
            timed = {line['name'] for line in _lines(self.path)[0] if line['kind'] == 'test'}
            missing = [name for name in reused if name not in timed]
            if missing:
                messages.append(f'{len(missing)} tests that passed before were not run again and have no times (an '
                                f'earlier version ran them): --reset measures them')
            self._append([{'kind': 'end', 'session': self.session, 'reused': list(reused), 'messages': messages}])
            self._prune()
        except OSError as exc:
            messages.append(f'{self.path.name}: {exc}')
        return messages

    def _append(self, lines):
        text = ''.join(json.dumps(line, separators=(',', ':'), allow_nan=False) + '\n' for line in lines)

        def append():
            with open(self.path, 'a', encoding='ascii', newline='\n') as handle:
                handle.write(text)
        with exclusive_lock(self.path):
            retry_on_windows_sharing(append)

    def _prune(self):
        with exclusive_lock(self.path):
            lines, _broken = _lines(self.path)
            count, kept = {}, []
            for line in reversed(lines):
                if line['kind'] in ('run', 'test'):
                    key = (line['kind'], line.get('key') or (line['group'], line['name']))
                    count[key] = count.get(key, 0) + 1
                    if count[key] > HISTORY:
                        continue
                kept.append(line)
            if len(kept) == len(lines):
                return
            used = {line['session'] for line in kept if line['kind'] in ('run', 'test')} | {self.session}
            partial = partial_path(self.path)
            partial.write_text(''.join(json.dumps(line, separators=(',', ':')) + '\n' for line in reversed(kept)
                                       if line['session'] in used), encoding='ascii', newline='\n')
            retry_on_windows_sharing(lambda: partial.replace(self.path))


def code_state(folder=None) -> dict:
    """{commit (short, None outside a git checkout), uncommitted (whether files of open_sol differ from it)} of a checkout
    (None: this one)."""
    folder = Path(__file__).resolve().parents[2] if folder is None else Path(folder)

    def git(*words):
        return subprocess.run(['git', '-C', str(folder), *words], capture_output=True, text=True, timeout=30,
                              check=True).stdout.strip()
    if not (folder / '.git').exists():
        return {'commit': None, 'uncommitted': None}
    try:
        return {'commit': git('rev-parse', '--short', 'HEAD'),
                'uncommitted': bool(git('status', '--porcelain', '--untracked-files=no', '--', 'open_sol'))}
    except (OSError, subprocess.SubprocessError):   # no git program: the version number alone
        return {'commit': None, 'uncommitted': None}


def _machine(gpu) -> dict:
    from ..core.machine import machine_record
    record = machine_record('gpu' if gpu else 'cpu')
    return {key: record[key] for key in ('cpu', 'gpu', 'threads')}


def _profiles(gpu) -> list:
    from ..model.time_estimate import stored_profile
    profiles = [stored_profile(backend)[0] for backend in (('cpu', 'gpu') if gpu else ('cpu',))]
    return [profile.record() for profile in profiles if profile is not None]


# ---- reading ----
@dataclass
class Times:
    """What `read` found: sessions {name: line}, runs (every measurement, oldest first), tests, reused (names the last
    session did not run again), notes (what the reader must know)."""
    path: Path
    sessions: dict = field(default_factory=dict)
    runs: list = field(default_factory=list)
    tests: list = field(default_factory=list)
    reused: tuple = ()
    notes: list = field(default_factory=list)

    def latest(self, before=None) -> dict:
        """{key: its last run line}; before: only of sessions that started before that one."""
        order = list(self.sessions)
        allowed = None if before is None else set(order[:order.index(before)])
        return {line['key']: line for line in self.runs if allowed is None or line['session'] in allowed}


def read(path) -> Times:
    """The times in a folder of self-test reports (or a file in one), else those of every results folder below `path`;
    FileNotFoundError when there are none."""
    path = Path(path)
    folder = path.parent if path.is_file() else path
    file = path if path.suffix == '.jsonl' else folder / FILE_NAME
    if file.is_file():
        return _read_file(file)
    if not folder.is_dir():
        raise FileNotFoundError(f'{path}: no such folder')
    times = _read_folders(folder)
    if not times.runs:
        raise FileNotFoundError(f'{folder}: neither {FILE_NAME} (python -m open_sol selftest --out {folder} writes it) '
                                f'nor results folders of runs that kept their times')
    return times


def _lines(path):
    """(the lines of the file, numbers of those that cannot be read: a program that died while it wrote)."""
    lines, broken = [], []
    text = retry_on_windows_sharing(lambda: path.read_text(encoding='utf-8'))
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                lines.append(json.loads(line))
            except ValueError:
                broken.append(number)
    return lines, broken


def _read_file(path) -> Times:
    lines, broken = _lines(path)
    times = Times(path)
    ends = {}
    for line in lines:
        if line['kind'] == 'session':
            if line['format'] != FORMAT_VERSION:
                raise ValueError(f"{path}: written in format {line['format']}, this version of open_sol reads "
                                 f'{FORMAT_VERSION}')
            times.sessions[line['session']] = line
        elif line['kind'] == 'run':
            times.runs.append(line)
        elif line['kind'] == 'test':
            times.tests.append(line)
        elif line['kind'] == 'end':
            ends[line['session']] = line
        else:
            raise ValueError(f"{path}: a line of kind {line['kind']!r}: written by a later version of open_sol")
    if broken:
        times.notes.append(f'{len(broken)} lines cannot be read (line {broken[0]}: the program ended while it wrote)')
    if times.sessions:
        last = next(reversed(times.sessions))
        end = ends.get(last)
        if end is None:
            times.notes.append(f'the self-test of {last} did not end: its runs up to there are here')
        else:
            times.reused = tuple(end['reused'])
            times.notes += end['messages']
    return times


def _read_folders(folder) -> Times:
    """Every summary.json below folder as a run of its own; one session per machine and version."""
    times, without = Times(folder), 0
    for path in sorted(folder.rglob('summary.json'), key=lambda path: path.stat().st_mtime):
        summary = json.loads(retry_on_windows_sharing(lambda: path.read_text(encoding='utf-8')))
        if not summary.get('run_times'):
            without += 1
            continue
        model = path.parent / 'model.json'
        types = ({item['name']: item['type'] for item in json.loads(model.read_text(encoding='utf-8'))['physics']}
                 if model.is_file() else {})
        machine = dict(summary['run_times'].get('machine') or {})
        environment, version = machine.pop('versions', {}), summary.get('open_sol_version')
        session = f"{machine.get('cpu')}, {machine.get('gpu')}, {machine.get('threads')} threads, open_sol {version}"
        times.sessions.setdefault(session, {
            'kind': 'session', 'session': session, 'version': version, 'commit': None, 'uncommitted': None,
            'machine': machine, 'environment': environment, 'subset': None, 'timing': summary['run_times']['level'],
            'profiles': []})
        name = path.parent.relative_to(folder).as_posix()
        times.runs.append({'kind': 'run', 'session': session, 'key': f'{RUN}/{name}', 'group': RUN, 'name': name,
                           'variant': None, 'run': None, 'position': None, 'status': summary['status'],
                           'measured': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(path.stat().st_mtime)),
                           'test_status': None, 'folder': str(path.parent), 'model': str(model),
                           'record': run_record(summary, types)})
    if without:
        times.notes.append(f'{without} results folders without run times (written by an earlier version)')
    return times
