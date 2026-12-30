"""The run history of this machine: one compact record of every run of a model that has a file (command line, api.run of a
path, Compute in the GUI, compare, self-tests), so that `history.query` can show the first, the previous and the
current run of a model, a module or everything.

An SQLite file beside the package, local_data/run_history/run_history.sqlite (OPEN_SOL_RUN_HISTORY names another file, or
'off'): git-ignored like the machine profile and the caches, one per checkout, never sent anywhere. It holds the paths
of the user's model files; everything that is written for others (json, csv, page) leaves them out.

A run belongs to a series: (model, problem, choice, backend).
    model     'example/<path below examples/>' | 'selftest/<case>/<run>' | 'file/<absolute path>'
    problem   digest of the model without its solver choices, texts and references (problem_digest)
    choice    digest of the solver choices that were asked for ('' Automatic). Not of what ran: an Automatic that picks
              another solver in a later version is the same series, and `history` says that the solver changed
    backend   'cpu' | 'gpu', the one that ran
Of a series the first completed run under every conditions_of stays (and the one declared the first: declare_first) and the
newest NEWEST; of a
model the newest PROBLEMS problems that are the file's own and as many others (another --set, another mesh)."""
import contextlib
import dataclasses
import functools
import hashlib
import json
import math
import os
import sqlite3
import threading
import time
import uuid
import zlib
from pathlib import Path

from .. import __version__
from ..core.local_data import local_data_folder
from ..model.selftest_cache import QUICK_TRACE
from . import records

VARIABLE = 'OPEN_SOL_RUN_HISTORY'     # path of the file, or 'off'
FILE_NAME = 'run_history.sqlite'
FORMAT_VERSION = 1                    # user_version of the file
EXAMPLE, SELFTEST, FILE = 'example', 'selftest', 'file'   # groups: what a model key starts with
VIAS = ('run', 'gui', 'compare', 'selftest')              # what started the run
COMPLETED = 'completed'
NEWEST = 6           # runs of a series that stay beside the first one
NOT_COMPLETED = 2    # of them at most so many that did not complete
PROBLEMS = 5         # problems of a model that stay (its own / with other values, each)
MAX_BYTES = 200 * 2**20       # above it the series that ran longest ago go
EXAMPLES_DIR = Path(__file__).resolve().parents[2] / 'examples'
AUTOMATIC = 'Automatic'
_CONDITIONS = ('machine', 'timing', 'cells', 'warm', 'via', 'versions')   # columns of conditions_of
_BUSY_SECONDS = 30.0  # another process writes
_SOLVER_KEYS = ('solvers', 'title', 'description', 'version', 'app', 'analytic_curves')   # of a model: no problem
_DEFAULTS_KEYS = ('backend', 'precision', 'memory_check', 'model_check')                  # of its solver_defaults
_DERIVED_KEYS = ('reference', 'tolerance')
# example folder of the physics packages that have none of their own name
_MODULES = {'em3d': 'em', 'eme': 'em', 'nlfd': 'em', 'superfluid': 'fluid', 'species': 'fluid', 'migration': 'potential'}
_COLUMNS = ('model', 'problem', 'choice', 'backend', 'title', 'file', 'choice_text', 'modules', 'types', 'as_file', 'as_written',
            'measured', 'status', 'seconds', 'declared_first', 'via', 'process', 'warm', 'timing', 'version', 'commit_id',
            'uncommitted', 'machine', 'versions', 'cells', 'repeats', 'brief', 'record')
_SERIES = ('model', 'problem', 'choice', 'backend')
_PROCESS = uuid.uuid4().hex[:12]      # runs with the same one ran the same code
_paused = 0
_runs_here = 0                        # runs this process has recorded: a later one is warm


@dataclasses.dataclass(frozen=True)
class Origin:
    """What a run is a run of. as_file / as_written: the problem / the solver choices are those of the model file."""
    model: str
    title: str
    problem: str
    choice: str
    choice_text: str
    file: str | None = None    # absolute path of the model file
    as_file: bool = True
    as_written: bool = True


# ---- on, off, where ----
def path():
    """Path of the history file (it need not exist); None: switched off."""
    text = os.environ.get(VARIABLE, '').strip()
    if text.lower() == 'off':
        return None
    return Path(text) if text else Path(local_data_folder('run_history')) / FILE_NAME


def enabled() -> bool:
    return path() is not None


@contextlib.contextmanager
def paused():
    """`origin` finds nothing meanwhile, so api.run records none of the runs of this process (the self-tests: they record
    those that count under their own names, with even_paused)."""
    global _paused
    _paused += 1
    try:
        yield
    finally:
        _paused -= 1


# ---- what a run is a run of ----
def origin(spec, file, even_paused=False) -> 'Origin | None':
    """The Origin of a run of `spec`, read from or saved as the model `file`; None without a file or while the history is
    off. Call it before the run, with the model as the user sees it (without schema.with_gui_run_features)."""
    if file is None or not enabled() or (_paused and not even_paused):
        return None
    from ..io.model_io import load_model
    file = Path(os.path.abspath(file))
    try:
        written = load_model(file)
    except (OSError, ValueError):   # never saved, or no longer readable: nothing to compare with
        written = None
    return _origin(model_key(file), spec, written, str(file))


def selftest_origin(name, run, spec, own) -> 'Origin | None':
    """The Origin of a run of a self-test; own False: of a variant, the same problem with other solver choices."""
    if not enabled():
        return None
    return dataclasses.replace(_origin(f'{SELFTEST}/{name}/{run}', spec, spec), as_written=own)


def model_key(file) -> str:
    file = Path(os.path.abspath(file))
    with contextlib.suppress(ValueError):
        return f'{EXAMPLE}/{file.relative_to(EXAMPLES_DIR).as_posix()}'
    return f'{FILE}/{os.path.normcase(file)}'


def _origin(model, spec, written, file=None) -> Origin:
    problem, (choice, text) = problem_digest(spec), choice_of(spec)
    return Origin(model, spec.title or '', problem, choice, text, file,
                  written is not None and (written is spec or problem_digest(written) == problem),
                  written is not None and (written is spec or choice_of(written)[0] == choice))


def problem_digest(spec) -> str:
    """Digest of what is computed: the model without solver choices, texts and references. Values that are the default of
    their field are left out, so a field that a later version adds changes no digest."""
    content = _content(spec)
    for key in _SOLVER_KEYS:
        content.pop(key, None)
    for physics in content.get('physics', ()):
        physics.pop('solvers', None)
    for key in _DEFAULTS_KEYS:
        content.get('solver_defaults', {}).pop(key, None)
    for derived in content.get('derived_values', ()):
        for key in _DERIVED_KEYS:
            derived.pop(key, None)
    return _digest({key: value for key, value in content.items() if value != {}})


def choice_of(spec) -> tuple:
    """(digest, words) of the solver choices a model asks for; ('', 'Automatic') without any. A setting at the default of
    its solver type counts as not given."""
    from ..model.schema import get_registry
    known = {item.name: item for item in get_registry().solver_types()}
    nodes = {node.name: node for node in spec.solvers}
    asked, words = {}, {}
    for physics in spec.physics:
        for role, name in physics.solvers.items():
            node = nodes.get(name)
            if node is None:   # the model checks say it
                continue
            params = {param.name: param for param in known[node.type].params} if node.type in known else {}
            settings = {name: value for name, value in node.settings.items()
                        if name not in params or value != params[name].default}
            asked[f'{physics.name}:{role}'] = [node.type, settings]
            shown = {name: value for name, value in node.settings.items()
                     if name in settings or params[name].kind == 'choice' and value != 'auto'}
            words.setdefault(_node_text(node.type, shown), []).append(f'{physics.name} {role}')
    precision = spec.solver_defaults.precision
    if precision != 'auto':
        asked['precision'] = precision
    text = '; '.join(f"{', '.join(places)}: {node}" for node, places in words.items()) or AUTOMATIC
    return (_digest(asked) if asked else '', text + ('' if precision == 'auto' else f' ({precision} precision)'))


def _node_text(type_name, settings) -> str:
    words = [str(value) if isinstance(value, str) and value != 'auto' else f'{name}={value}'
                for name, value in settings.items()]
    return ' '.join([type_name, *words])


def _content(value):
    if dataclasses.is_dataclass(value):
        found = {}
        for item in dataclasses.fields(value):
            inner = getattr(value, item.name)
            default = item.default if item.default is not dataclasses.MISSING else (
                item.default_factory() if item.default_factory is not dataclasses.MISSING else dataclasses.MISSING)
            if default is dataclasses.MISSING or inner != default:
                found[item.name] = _content(inner)
        return found
    if isinstance(value, dict):
        return {str(key): _content(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [_content(inner) for inner in value]
    return value


def _digest(content) -> str:
    return hashlib.sha1(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---- the code that runs ----
@functools.lru_cache(maxsize=4)
def code_state(folder=None) -> dict:
    """records.code_state, asked once per process: the program that runs is the one that was loaded."""
    return records.code_state(folder)


def prepare() -> None:
    """Ask git beside the run, so that the end of the run does not wait for it."""
    threading.Thread(target=code_state, daemon=True, name='run history').start()


# ---- write ----
def add_run(source, summary, types, via, code_folder=None, warm=None) -> 'int | None':
    """Record a run that ended: source its Origin, summary the content of its summary.json (at least run_times and status),
    types {physics: type name}. Returns the id; None without an origin, while switched off, and for a run that never
    started its clock (an invalid model). warm: whether its program ran a model before (None: whether this one did)."""
    if source is None or not enabled() or not summary.get('run_times'):
        return None
    machine = dict(summary['run_times'].get('machine') or {})
    versions = machine.pop('versions', {})
    own = summary['run_times']['wall_seconds']   # the list may end with the run itself: no repeat of it
    repeats = [entry['wall_seconds'] for entry in summary['run_times'].get('repeats') or ()
               if not entry['cold'] and entry['wall_seconds'] != own]
    return add_record(source, records.run_record(summary, types), summary['status'], via, machine, versions, repeats,
                      version=summary.get('open_sol_version') or __version__, code_folder=code_folder,
                      warm=True if repeats and warm is None else warm)


def add_stopped(source, status, seconds, backend, types, via, study=None, peak_bytes=None, machine=None, code_folder=None):
    """Record a run whose program was stopped or died before it wrote a summary: how it ended (never 'completed') and
    after how many seconds. Returns the id or None, as add_run."""
    if status == COMPLETED:
        raise ValueError('a completed run has a summary: add_run')
    summary = {'status': status, 'model': {'study_type': study}, 'run_times': {
        'level': 'basic', 'backend': backend, 'wall_seconds': seconds, 'not_covered_seconds': seconds, 'parts': {},
        'steps': {}, 'machine': dict(machine or {}), 'memory': {'host': {'peak_bytes': peak_bytes}}}}
    return add_run(source, summary, types, via, code_folder, warm=False)


def add_record(source, record, status, via, machine, versions=None, repeats=(), version=__version__, code_folder=None,
               measured=None, process=None, warm=None) -> 'int | None':
    """Record a run by its records.run_record. measured: seconds since 1970 (None: now)."""
    global _runs_here
    if source is None or not enabled():
        return None
    if via not in VIAS:
        raise ValueError(f'via must be one of {VIAS}, got {via!r}')
    if warm is None:
        warm = _runs_here > 0
    _runs_here += 1
    from .history import brief_of   # the short form the query reads: total, boxes, memory, iterations
    brief = brief_of(record)
    code = code_state(None if code_folder is None else str(code_folder))
    types = sorted({entry['type'] for entry in record['physics'].values() if entry['type']})
    row = {'model': source.model, 'problem': source.problem, 'choice': source.choice, 'backend': record['backend'],
           'title': source.title, 'file': source.file, 'choice_text': source.choice_text,
           'modules': _listed(_modules(source.model, types)), 'types': _listed(types),
           'as_file': source.as_file, 'as_written': source.as_written,
           'measured': time.time() if measured is None else measured, 'status': status, 'seconds': brief['seconds'],
           'declared_first': 0, 'via': via, 'process': process or _PROCESS, 'warm': warm, 'timing': record['level'],
           'version': version, 'commit_id': code['commit'], 'uncommitted': code['uncommitted'],
           'machine': _text(machine), 'versions': _text(versions or {}), 'cells': record['cells'],
           'repeats': _text(list(repeats)), 'brief': _packed(brief),
           'record': _packed({key: value for key, value in record.items() if key != 'functions'})}
    with _connected(write=True) as database:
        run_id = database.execute(f"INSERT INTO runs ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(_COLUMNS))})",
                                  [row[name] for name in _COLUMNS]).lastrowid
        _prune(database, row)
    return run_id


def declare_first(run_id) -> None:
    """This run is the first of its series from now on (KeyError: no such run; ValueError: it did not complete)."""
    with _connected(write=True) as database:
        row = database.execute(f"SELECT status, {', '.join(_SERIES)} FROM runs WHERE id = ?", [run_id]).fetchone()
        if row is None:
            raise KeyError(f'the run history has no run {run_id}')
        if row['status'] != COMPLETED:
            raise ValueError(f"run {run_id} ended {row['status']}: only a completed run can be the first")
        database.execute(f'UPDATE runs SET declared_first = (id = ?) WHERE {_same_series()}',
                         [run_id, *(row[name] for name in _SERIES)])


def conditions_of(row) -> tuple:
    """What must be equal for the times of two runs to be compared. A self-test keeps fewer snapshots, and one that was
    told every call of a function (selftest_cache.call_trace; the records before that was kept too) ran slower."""
    return (*(row[name] for name in _CONDITIONS[:-2]), row['via'] == SELFTEST, slowly_traced(row['via'], row['versions']))


def slowly_traced(via, versions) -> bool:
    """versions: the packages of a run, as a dict or as its text."""
    return via == SELFTEST and QUICK_TRACE not in (versions if isinstance(versions, str) else versions.values())


def _same_series() -> str:
    return ' AND '.join(f'{name} IS ?' for name in _SERIES)


def _prune(database, row):
    """Keep of the series of the new run, and of the problems of its model, what the head of this file says."""
    rows = database.execute(f"SELECT id, status, declared_first, {', '.join(_CONDITIONS)} FROM runs WHERE {_same_series()} "
                            'ORDER BY id DESC', [row[name] for name in _SERIES]).fetchall()
    completed = [entry['id'] for entry in rows if entry['status'] == COMPLETED]
    firsts = {conditions_of(entry): entry['id'] for entry in rows if entry['status'] == COMPLETED}
    failed = [entry['id'] for entry in rows if entry['status'] != COMPLETED]
    declared = [entry['id'] for entry in rows if entry['declared_first']]
    kept = {*firsts.values(), *declared, *completed[:NEWEST], *failed[:NOT_COMPLETED]}
    _delete(database, 'id', [entry['id'] for entry in rows if entry['id'] not in kept])
    problems = [entry['problem'] for entry in database.execute(
        'SELECT problem, MAX(id) AS newest FROM runs WHERE model = ? GROUP BY problem HAVING MAX(as_file) = ? '
        'ORDER BY newest DESC', [row['model'], int(row['as_file'])])]
    for problem in problems[PROBLEMS:]:
        database.execute('DELETE FROM runs WHERE model = ? AND problem = ?', [row['model'], problem])
    size = (database.execute('PRAGMA page_count').fetchone()[0] - database.execute('PRAGMA freelist_count').fetchone()[0]
            ) * database.execute('PRAGMA page_size').fetchone()[0]
    if size > MAX_BYTES:   # a tenth at once: not again after every run
        oldest = database.execute(f"SELECT {', '.join(_SERIES)}, COUNT(*) AS runs FROM runs GROUP BY "
                                  f"{', '.join(_SERIES)} ORDER BY MAX(id)").fetchall()
        surplus = math.ceil(0.1 * sum(entry['runs'] for entry in oldest))
        for entry in oldest[:-1]:
            if surplus <= 0:
                break
            surplus -= entry['runs']
            database.execute(f'DELETE FROM runs WHERE {_same_series()}', [entry[name] for name in _SERIES])


def _delete(database, column, values):
    database.executemany(f'DELETE FROM runs WHERE {column} = ?', [(value,) for value in values])


# ---- read ----
def rows(where='', values=(), columns=_COLUMNS) -> list:
    """The stored runs as dicts, oldest first (without `brief` and `record` unless named: they are packed, see unpacked);
    [] without a history."""
    file = path()
    if file is None or not file.is_file():
        return []
    with _connected() as database:
        return [dict(row) for row in database.execute(
            f"SELECT id, {', '.join(columns)} FROM runs {'WHERE ' + where if where else ''} ORDER BY id", list(values))]


def run_record(run_id) -> dict:
    """The whole records.run_record of a stored run: steps with phases, solvers with counters, estimate (KeyError)."""
    found = rows('id = ?', [run_id], ('record',))
    if not found:
        raise KeyError(f'the run history has no run {run_id}')
    return unpacked(found[0]['record'])


def unpacked(data) -> dict:
    return json.loads(zlib.decompress(data))


def loads(text):
    return json.loads(text)


def _packed(content) -> bytes:
    return zlib.compress(_text(content).encode(), 6)


def _text(content) -> str:
    return json.dumps(content, separators=(',', ':'), sort_keys=True)


def _listed(names) -> str:
    return ''.join(f'|{name}' for name in names) + '|'


def _modules(model, types) -> list:
    """The modules a run belongs to: the folder of an example, else those of its physics types."""
    group, _, rest = model.partition('/')
    if group == EXAMPLE and '/' in rest:
        return [rest.split('/')[0]]
    from ..model.schema import get_registry
    known = {item.name: item for item in get_registry().physics_types()}
    found = set()
    for name in types:
        for value in vars(known[name]).values() if name in known else ():
            place = getattr(value, '__module__', None) if callable(value) else None
            if place and place.startswith('open_sol.physics.'):
                package = place.split('.')[2]
                found.add(_MODULES.get(package, package))
    return sorted(found)


@contextlib.contextmanager
def _connected(write=False):
    """The open file: one transaction that waits for other processes, committed at the end, closed on the way out."""
    file = path()
    if file is None:
        raise ValueError(f'the run history is switched off ({VARIABLE}=off)')
    if write:
        file.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(file, timeout=_BUSY_SECONDS, isolation_level=None)
    try:
        database.row_factory = sqlite3.Row
        database.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
        version = database.execute('PRAGMA user_version').fetchone()[0]
        if version == 0 and write:
            database.execute(f"CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, {', '.join(_COLUMNS)})")
            database.execute(f"CREATE INDEX series ON runs ({', '.join(_SERIES)}, id)")
            database.execute(f'PRAGMA user_version = {FORMAT_VERSION}')
        elif version != FORMAT_VERSION:
            raise ValueError(f'{file}: run history of format {version}, this version of open_sol reads {FORMAT_VERSION}')
        yield database
        database.execute('COMMIT')
    finally:
        database.close()   # an open transaction is rolled back
