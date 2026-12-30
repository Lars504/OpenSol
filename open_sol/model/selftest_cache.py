"""Selftest reuse cache (selftest_cache.json in the report directory): a case that passed or an example that ran to a
verdict is reused, not rerun, while every package code unit (top-level function, class, a file's module-level code)
its last run depended on is unchanged; the shared plumbing files of UNTRACKED_PATHS are no dependency."""
import ast
import functools
import gc
import hashlib
import importlib.metadata
import importlib.util
import math
import os
import pickle
import platform
import sys
import threading
import time
from pathlib import Path

CACHE_FILE = 'selftest_cache.json'
SECTIONS = ('cases', 'examples')
# per section the record statuses kept for reuse: 'failed' and 'error' always rerun (a failure stays visible until fixed,
# even when the fix is in an UNTRACKED_PATHS file)
REUSABLE_STATUSES = {'cases': ('passed',), 'examples': ('passed', 'no_tolerance')}
MODULE_UNIT = '<module>'   # a file's module-level code: imports, constants, kernel sources, data classes
# Shared plumbing every build or run passes through (the runner, model building / validation / specs / estimates,
# material merging, results I/O, GUI): no dependency of any case, and the names its code uses are not followed, so an
# edit there reruns nothing. Run `selftest --reset` (e.g. overnight) after editing them. Package paths ('/', a trailing
# '/' = a folder); solvers, meshers, fem and physics stay tracked (a case depends on them only when it runs them).
UNTRACKED_PATHS = ('api/', '__main__.py', 'model/builder.py', 'model/validate.py', 'model/schema.py',
                   'model/spec.py', 'model/session.py', 'model/study.py', 'model/study_adaptation.py', 'model/expressions.py', 'model/definition_helpers.py',
                   'model/sweep_reuse.py', 'model/study_sampling.py',
                   'model/describe.py', 'model/meshing.py', 'model/estimates.py', 'model/time_estimate.py',
                   'model/symmetry_check.py', 'model/periodic_sides.py', 'model/unset_values.py',
                   'core/memory_estimate.py', 'core/time_estimate.py', 'core/run_times.py',
                   'core/machine.py', 'core/host_memory.py', 'solvers/step_times.py',
                   'times_report/records.py', 'times_report/history_store.py',
                   'materials/__init__.py', 'io/', 'gui/')
_NONFINITE_FLOATS = {'nan': math.nan, 'inf': math.inf, '-inf': -math.inf}   # read_json text of non-finite floats
_ROOT = os.path.normcase(str(Path(__file__).resolve().parents[1]))   # the open_sol package folder
_MAX_REEXPORTS = 8   # import hops followed to the module defining an imported name
# code whose run reads module-level data built at import time in a whole folder (the library Materials of REGISTRY:
# their files run no code during a case): touching it makes every file of the folder a dependency (MODULE_UNIT)
_DATA_FOLDER_READERS = {'materials/_base.py': 'materials/'}
_PACKAGE_PATHS = {}  # co_filename -> package path or None
_IMPORT_MAPS = {}    # module name -> _import_map


def _package_path(filename):
    """'core/constants.py' style path of a .py file inside the package (normcase), else None."""
    try:
        return _PACKAGE_PATHS[filename]
    except KeyError:
        pass
    full_path = os.path.normcase(os.path.abspath(filename))
    path = (os.path.relpath(full_path, _ROOT).replace(os.sep, '/')
            if full_path.startswith(_ROOT + os.sep) and full_path.endswith('.py') else None)
    _PACKAGE_PATHS[filename] = path
    return path


_OWN_PATH = _package_path(__file__)   # the tracer's own frames are no dependency
_UNTRACKED = tuple(os.path.normcase(path).replace(os.sep, '/') for path in UNTRACKED_PATHS)   # as _package_path


def _untracked(path):
    """True for the tracer's own file and the UNTRACKED_PATHS files / folders."""
    return path == _OWN_PATH or any(path == entry or (entry.endswith('/') and path.startswith(entry))
                                    for entry in _UNTRACKED)


def file_hash(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


class _FileUnits:
    """Code units of one package file: hashes {unit name: sha1} and refs {unit name: names its code uses}, both with
    MODULE_UNIT."""

    __slots__ = ('hashes', 'refs')

    def __init__(self, hashes, refs):
        self.hashes = hashes
        self.refs = refs


def _is_unit(node):
    """A top-level function, or an undecorated class with methods (a decorated / method-less class, e.g. a dataclass,
    belongs to MODULE_UNIT: its generated methods never run as package code, so the trace cannot see it used)."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return True
    return (isinstance(node, ast.ClassDef) and not node.decorator_list
            and any(isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) for item in node.body))


def _dump(node):
    """ast.dump of a node without docstrings (comments, blank lines, positions and docstrings do not count)."""
    for inner in ast.walk(node):
        body = getattr(inner, 'body', None)
        if (isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            inner.body = body[1:]
    return ast.dump(node)


def _used_names(node):
    """Names and attribute names in a node's code."""
    return {inner.id if isinstance(inner, ast.Name) else inner.attr
            for inner in ast.walk(node) if isinstance(inner, (ast.Name, ast.Attribute))}


def _sha1(text):
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


def _file_units(full_path):
    """_FileUnits of a .py file; an unreadable or unparsable file is one MODULE_UNIT of its bytes."""
    try:
        source = Path(full_path).read_bytes()
    except OSError:
        return _FileUnits({MODULE_UNIT: None}, {MODULE_UNIT: frozenset()})
    return _source_units(source)


def _source_units(source):
    """_FileUnits of a .py file's bytes; undecodable or unparsable bytes are one MODULE_UNIT of their sha1."""
    try:
        tree = ast.parse(source.decode('utf-8'))
    except (SyntaxError, ValueError):   # UnicodeDecodeError is a ValueError
        return _FileUnits({MODULE_UNIT: hashlib.sha1(source).hexdigest()}, {MODULE_UNIT: frozenset()})
    body = tree.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]   # the module docstring
    dumps, refs, module_dumps, module_refs = {}, {}, [], set()
    for node in body:
        if _is_unit(node):
            dumps.setdefault(node.name, []).append(_dump(node))
            refs.setdefault(node.name, set()).update(_used_names(node))
        else:
            module_dumps.append(_dump(node))
            module_refs.update(_used_names(node))
    hashes = {name: _sha1('\n'.join(parts)) for name, parts in dumps.items()}
    hashes[MODULE_UNIT] = _sha1('\n'.join(module_dumps))
    refs = {name: frozenset(names) for name, names in refs.items()}
    refs[MODULE_UNIT] = frozenset(module_refs)
    return _FileUnits(hashes, refs)


@functools.cache
def package_units():
    """{package path: _FileUnits} of every .py file of the package, snapshot once per process from the bytes read now;
    a file whose sha1 matches its _UNITS_STORE entry is not parsed again (the store is rewritten when any differ)."""
    stored = _read_units_store()
    units, entries = {}, {}
    for folder, subfolder_names, file_names in os.walk(_ROOT):
        subfolder_names[:] = [name for name in subfolder_names if name != '__pycache__' and not name.startswith('.')]
        for name in file_names:
            if not name.endswith('.py'):
                continue
            full_path = os.path.join(folder, name)
            path = _package_path(full_path)
            try:
                source = Path(full_path).read_bytes()
            except OSError:   # unreadable now: one None MODULE_UNIT, not stored
                units[path] = _FileUnits({MODULE_UNIT: None}, {MODULE_UNIT: frozenset()})
                continue
            digest = hashlib.sha1(source).hexdigest()
            entry = stored.get(path)
            if entry is None or entry[0] != digest:
                file_units = _source_units(source)
                entry = (digest, file_units.hashes, file_units.refs)
            entries[path] = entry
            units[path] = _FileUnits(entry[1], entry[2])
    if entries != stored:   # a changed, new or removed file (the tuples compare by digest first)
        _write_units_store(entries)
    return units


# Parsed units of the package files by their sha1, kept between processes (git-ignored, beside the .pyc files); valid
# only for the same Python and the same hashing code (_units_store_key)
_UNITS_STORE = os.path.join(_ROOT, '__pycache__', 'selftest_units.pickle')


def _units_store_key():
    """Python version and sha1 of this file: another ast.dump or another unit rule invalidates the whole store."""
    return sys.version, file_hash(__file__)


def _read_units_store():
    """{package path: (sha1, hashes, refs)} of _UNITS_STORE; {} when missing, damaged or of another _units_store_key."""
    try:
        with open(_UNITS_STORE, 'rb') as store:
            saved = pickle.load(store)
    except FileNotFoundError:
        return {}
    except (OSError, EOFError, pickle.UnpicklingError, ValueError):   # damaged: every file is parsed, the store rewritten
        return {}
    if not isinstance(saved, dict) or saved.get('key') != _units_store_key() or not isinstance(saved.get('files'), dict):
        return {}
    return saved['files']


def _write_units_store(entries):
    """Replace _UNITS_STORE atomically; a concurrent selftest holding it open (Windows) keeps the old one."""
    os.makedirs(os.path.dirname(_UNITS_STORE), exist_ok=True)
    temporary = f'{_UNITS_STORE}.{os.getpid()}.tmp'
    with open(temporary, 'wb') as store:
        pickle.dump({'key': _units_store_key(), 'files': entries}, store, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        os.replace(temporary, _UNITS_STORE)
    except PermissionError:   # the other process' store serves; the next run rewrites it if still stale
        os.remove(temporary)


def unit_hash(unit_id):
    """sha1 of a 'path::name' unit id in this process' snapshot; None when the file or unit does not exist."""
    path, _, name = unit_id.partition('::')
    file_units = package_units().get(path)
    return None if file_units is None else file_units.hashes.get(name)


def environment_key(backends, device_name):
    """What a reused record must share with this run: Python, numpy / scipy / cupy / numba and the optional solver
    package versions, the gmsh program (path, size, mtime), backends, device."""
    def version(module_name, distribution=None):
        module = sys.modules.get(module_name)
        if module is not None and getattr(module, '__version__', None) is not None:
            return module.__version__
        try:
            return importlib.metadata.version(distribution or module_name)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {'python': platform.python_version(), 'numpy': version('numpy'), 'scipy': version('scipy'),
            'cupy': version('cupy'), 'numba': version('numba'), 'nvmath': version('nvmath', 'nvmath-python'),
            'pydiso': version('pydiso'), 'mumps': version('mumps', 'python-mumps'), 'gmsh': _gmsh_program(),
            'backends': list(backends), 'device': device_name}


def _gmsh_program():
    """'path size mtime' of the gmsh program meshing uses (OPEN_SOL_GMSH, else the PATH), None when not found."""
    import shutil
    path = os.environ.get('OPEN_SOL_GMSH') or shutil.which('gmsh')
    try:
        stat = os.stat(path) if path else None
    except OSError:
        return None
    return None if stat is None else f'{path} {stat.st_size} {int(stat.st_mtime)}'


_MONITORING_ID = 4   # sys.monitoring tool id of DependencyTrace: 0, 1, 2, 5 are debugger, coverage, profiler, optimizer
QUICK_TRACE = 'sys.monitoring'


def call_trace() -> str:
    """How a trace here tells the code that runs: QUICK_TRACE, or 'sys.settrace' (every call is told: Python code runs up
    to 1.7 times slower). Kept beside the times of a self-test."""
    return QUICK_TRACE if hasattr(sys, 'monitoring') and sys.gettrace() is None else 'sys.settrace'


def _monitor_codes(tool_id=_MONITORING_ID):
    """Record by sys.monitoring what runs from now on -> stop() -> [(code, None)]; None where Python has no
    sys.monitoring or the tool id is in use. Told are the start of a function and the resumption of a generator that
    was started before."""
    monitoring = getattr(sys, 'monitoring', None)
    if monitoring is None or monitoring.get_tool(tool_id) is not None:
        return None
    monitoring.use_tool_id(tool_id, 'open_sol selftest dependencies')
    events, codes = monitoring.events, []

    def once(code, *_arguments):
        codes.append(code)
        return monitoring.DISABLE

    def thrown(code, *_arguments):   # this event cannot be switched off
        codes.append(code)
    callbacks = {events.PY_START: once, events.PY_RESUME: once, events.PY_THROW: thrown}

    def stop():
        monitoring.set_events(tool_id, events.NO_EVENTS)
        for event in callbacks:
            monitoring.register_callback(tool_id, event, None)
        monitoring.free_tool_id(tool_id)
        return [(code, None) for code in list(codes)]
    try:
        for event, callback in callbacks.items():
            monitoring.register_callback(tool_id, event, callback)
        monitoring.set_events(tool_id, events.PY_START | events.PY_RESUME | events.PY_THROW)
        # without it, code that an earlier trace was told of stays silent: its unit would be missed, a stale pass reused
        monitoring.restart_events()
    except BaseException:   # an interrupt here: no __exit__ will free the id
        stop()
        raise
    return stop


def _trace_codes():
    """Record by sys.settrace the calls from now on -> stop() -> [(code, module name of its globals)]."""
    codes = {}   # by id: code objects of two files are equal when their text and line are, and hash slowly

    def trace_call(frame, event, arg):
        code = frame.f_code
        if id(code) not in codes:
            codes[id(code)] = (code, frame.f_globals.get('__name__'))
        # None: no line events in this frame

    def stop():
        sys.settrace(None)
        threading.settrace(None)
        return list(codes.values())   # one C call: safe against a still-tracing thread
    threading.settrace(trace_call)
    sys.settrace(trace_call)
    return stop


class DependencyTrace:
    """Context manager recording the code objects that run inside it; units() -> the package code units they depend on.
    Unavailable under another tracer (debugger). With sys.monitoring (Python 3.12+) every code object is told once and
    then runs at full speed, in all threads; else, or while another trace holds the tool id, sys.settrace tells every
    call (slower), in this thread and those started inside."""

    def __init__(self):
        self.available = False
        self._codes = []   # (code, module name of its globals; None: code_units looks it up)

    def __enter__(self):
        self.available = sys.gettrace() is None
        if self.available:
            self._stop = _monitor_codes() or _trace_codes()
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        if self.available:
            self._codes = self._stop()
        return False

    def units(self):
        """Unit ids 'path::name' (None when tracing was unavailable): the units whose code ran, MODULE_UNIT and its
        references (kernel twin factories, feature callbacks) of every touched file, the units the run code names, and
        those that named units name in turn when they did not run themselves (memoised getters, numba factories).
        Code of the untracked files is skipped (no unit, its names not followed) and their units are dropped."""
        if not self.available:
            return None
        return code_units(self._codes)


def code_units(codes, keep=None, module_refs=True, second_hop=True):
    """Unit ids 'path::name' of run code objects [(code, module name of its globals, None: looked up)]: the units whose
    code ran, MODULE_UNIT of every touched file and the units the run code names; module_refs: also the units a touched
    file's MODULE_UNIT names; second_hop: those named units name in turn. keep(path) False drops a file like the
    untracked ones (no unit, its names not followed); the case profilers' narrower dependency set."""
    files = package_units()
    module_names = _module_names()

    def kept(path):
        return path is not None and not _untracked(path) and (keep is None or keep(path))
    executed, named, touched = set(), set(), {}
    for code, module_name in codes:
        path = _package_path(code.co_filename)
        if not kept(path):
            continue
        module_name = module_name or module_names.get(path)
        touched[path] = module_name
        top = code.co_qualname.partition('.')[0]
        file_units = files.get(path)
        executed.add((path, top if file_units is not None and top in file_units.hashes else MODULE_UNIT))
        named |= _unit_refs(path, module_name, frozenset(code.co_names + code.co_varnames + code.co_freevars))
    for path, module_name in touched.items():
        named.add((path, MODULE_UNIT))
        if module_refs and path in files:
            named |= _unit_refs(path, module_name, files[path].refs[MODULE_UNIT])
        folder = _DATA_FOLDER_READERS.get(path)
        if folder is not None:
            named |= {(data_path, MODULE_UNIT) for data_path in files if data_path.startswith(folder)}
    second = set()
    if second_hop:   # the units named units name; past that hop only through numba dispatchers (njit chains)
        frontier, first_hop = named - executed, True
        while frontier:
            found = set()
            for path, unit in frontier:
                if (unit != MODULE_UNIT and path in files and unit in files[path].refs and kept(path)
                        and (first_hop or _compiled_unit(module_names.get(path), unit))):
                    found |= _unit_refs(path, module_names.get(path), files[path].refs[unit])
            frontier = found - executed - named - second
            second |= frontier
            first_hop = False
    return {f'{path}::{unit}' for path, unit in executed | named | second if kept(path)}


def _compiled_unit(module_name, unit):
    """True when a module's global of that name is a numba dispatcher (its callees never run as traced Python)."""
    return hasattr(getattr(sys.modules.get(module_name), unit, None), 'py_func')


def _module_names():
    """{package path: module name} of the imported package modules."""
    names = {}
    for name, module in list(sys.modules.items()):
        file_name = getattr(module, '__file__', None)
        path = None if file_name is None else _package_path(file_name)
        if path is not None:
            names[path] = name
    return names


def _module_path(module_name):
    file_name = getattr(sys.modules.get(module_name), '__file__', None)
    return None if file_name is None else _package_path(file_name)


def _unit_refs(path, module_name, names):
    """(path, unit) pairs the names used by code of module_name (file path) refer to: its own units and the imported
    names followed to their defining package module."""
    file_units = package_units().get(path)
    found = set() if file_units is None else {(path, name) for name in names & file_units.hashes.keys()}
    imports = _import_map(module_name) if module_name else {}
    for name in names & imports.keys():
        found |= _imported_units(module_name, name, names)
    return found


def _imported_units(module_name, name, names):
    """(path, unit) pairs of an imported name: MODULE_UNIT of every package module on its re-export chain, plus the
    defining module's unit of that name, or for a module object the units of it named in `names`."""
    found = set()
    entry = _import_map(module_name).get(name)
    for _ in range(_MAX_REEXPORTS):
        if entry is None:
            break
        source, attribute = entry
        submodule = source if attribute is None else f'{source}.{attribute}'
        if attribute is None or submodule in sys.modules:   # a module object: names used on it are its attributes
            path = _module_path(submodule)
            file_units = None if path is None else package_units().get(path)
            if path is not None:
                found.add((path, MODULE_UNIT))
            if file_units is not None:
                found |= {(path, unit) for unit in names & file_units.hashes.keys()}
            break
        path = _module_path(source)
        if path is None:
            break
        found.add((path, MODULE_UNIT))
        file_units = package_units().get(path)
        if file_units is not None and attribute in file_units.hashes:
            found.add((path, attribute))
            break
        entry = _import_map(source).get(attribute)
    return found


def _import_map(module_name):
    """{local name: (absolute source module, imported name or None for `import x`)} of every import statement (any
    scope) in a package module's file; {} outside the package."""
    if module_name in _IMPORT_MAPS:
        return _IMPORT_MAPS[module_name]
    imports = {}
    module = sys.modules.get(module_name)
    file_name = getattr(module, '__file__', None)
    if file_name is not None and _package_path(file_name) is not None:
        try:
            tree = ast.parse(Path(file_name).read_text(encoding='utf-8'))
        except (OSError, SyntaxError, ValueError):   # unreadable now: the traced units themselves still count
            tree = None
        package = module.__package__ or module_name.rpartition('.')[0]
        for node in [] if tree is None else ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                try:
                    source = (importlib.util.resolve_name('.' * node.level + (node.module or ''), package)
                              if node.level else node.module)
                except (ImportError, ValueError):
                    continue
                for alias in node.names:
                    if alias.name != '*':
                        imports[alias.asname or alias.name] = (source, alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top_name = alias.name.partition('.')[0]
                    imports[alias.asname or top_name] = (alias.name if alias.asname else top_name, None)
    _IMPORT_MAPS[module_name] = imports
    return imports


def _with_nonfinite_floats(value):
    """Copy of a JSON value with the strings 'nan' / 'inf' / '-inf' (json_safe text of non-finite floats) back as
    floats, in nested dicts and lists too."""
    if isinstance(value, str):
        return _NONFINITE_FLOATS.get(value, value)
    if isinstance(value, dict):
        return {key: _with_nonfinite_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_with_nonfinite_floats(item) for item in value]
    return value


class SelftestCache:
    """selftest_cache.json: per case / example the record of its last reusable run, its environment, an input
    hash (example model file) and the hashes of the package code units it depended on; reusable while all of them are
    unchanged. 'wall_times' keeps the last run time of every key whatever its status (progress estimates). Several runs
    may share the file: `write` takes in what others wrote meanwhile and adds what this one stored or dropped."""

    def __init__(self, path, environment):
        self.path = Path(path)
        self.environment = environment
        package_units()   # the snapshot this run's records are compared and stored against
        self.entries = {section: {} for section in SECTIONS}
        self.wall_times = {section: {} for section in SECTIONS}
        self._changed = {section: set() for section in SECTIONS}   # keys of `entries` stored or dropped since the read
        self._timed = {section: set() for section in SECTIONS}
        self._version = None   # shared_file.file_version of the file that was read
        self._read()
        # the parsed records (tens of MB of dicts), modules and registry live the whole selftest: out of the cyclic gc,
        # else every release_session gc.collect() walks them (~0.45 s per run); JSON data has no cycles to miss
        gc.freeze()

    def _read(self):
        """Take in the file, except the keys that this process changed."""
        from ..core.shared_file import file_version   # here, not at import: run_all_profilers
        from ..io.results_io import read_json                # loads this file on its own
        version = file_version(self.path)
        if version is None or version == self._version:
            return
        try:
            saved = read_json(self.path)
        except ValueError:   # a damaged cache file: everything runs and the file is rewritten
            return
        self._version = version
        for section in SECTIONS:
            for own, changed, found in ((self.entries, self._changed, saved.get(section)),
                                        (self.wall_times, self._timed, (saved.get('wall_times') or {}).get(section))):
                kept = {key: own[section][key] for key in changed[section] if key in own[section]}
                own[section] = {**{key: value for key, value in (found or {}).items() if key not in changed[section]},
                                **kept}

    def last_wall_time(self, section, key):
        """Seconds of the key's last run (else of its stored record), None when never timed."""
        seconds = self.wall_times[section].get(key)
        if seconds is None:
            seconds = (self.entries[section].get(key) or {}).get('record', {}).get('wall_time')
        return None if seconds is None else float(seconds)

    def record_wall_time(self, section, key, seconds):
        self.wall_times[section][key] = float(seconds)
        self._timed[section].add(key)

    def reusable_record(self, section, key, input_hash=None):
        """The stored record (marked reused, non-finite numbers back as floats, as in a fresh record) when nothing it
        depends on changed, else None (also for an entry of the older file-level format)."""
        entry = self.entries[section].get(key)
        if (entry is None or entry.get('units') is None or entry['environment'] != self.environment
                or entry['input_hash'] != input_hash
                or entry['record'].get('status') not in REUSABLE_STATUSES[section]
                or any(unit_hash(unit_id) != digest for unit_id, digest in entry['units'].items())):
            return None
        return dict(_with_nonfinite_floats(entry['record']), reused=True, reused_from=entry['time'])

    def store(self, section, key, record, units, input_hash=None):
        """Keep a record of a REUSABLE_STATUSES status with its units (None: not traced) for reuse; drop the entry
        otherwise."""
        self._changed[section].add(key)
        if units is None or record.get('status') not in REUSABLE_STATUSES[section]:
            self.entries[section].pop(key, None)
            return
        self.entries[section][key] = {
            'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'environment': self.environment, 'input_hash': input_hash,
            'units': {unit_id: unit_hash(unit_id) for unit_id in sorted(units)},   # None (new unit): stale next run
            'record': record}

    def write(self):
        from ..core.shared_file import exclusive_lock, file_version
        from ..io.results_io import write_json
        with exclusive_lock(self.path):   # from reading again to replacing: no other run writes in between
            self._read()
            write_json(self.path, {**self.entries, 'wall_times': self.wall_times})
            self._version = file_version(self.path)
        self._changed, self._timed = ({section: set() for section in SECTIONS} for _ in range(2))
