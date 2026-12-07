"""Qt-free settings of the browser GUI: the recent models, the theme and the window registry kept in a JSON file, the
rest for this process only.

AppSettings: the `saved` keys of SETTINGS (recent_files, theme, web_windows) are one JSON object in the user config directory
(<config>/<SETTINGS_ORGANIZATION>/<SETTINGS_APPLICATION>.json, <config> = %APPDATA% / ~/Library/Application Support /
$XDG_CONFIG_HOME or ~/.config). Several processes (one per window, as the Qt GUI) share the file: every write takes an
inter-process lock (<file>.lock), re-reads the file, changes only its own key and replaces the file atomically (temp
file + os.replace), so concurrent windows never drop each other's keys. Every other key (layout, front tabs, plot
styles, file-dialog folders, auto-play) lives in memory for this process (one window) and starts from its
default at every start. Unknown keys raise; keys the file holds that SETTINGS does not save are kept, not shown.
Dict-valued keys (directories, plot styles, layout, front tabs) merge per entry; a None entry / value resets it.

The Examples menu catalog (ExampleCatalog, examples_menu_tree) lives in app_state.examples (shared with the Qt GUI);
it and EXAMPLES_DIR are re-exported here (settings_api, model_view)."""
import json
import math
import os
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path

from ..app_state.defaults import SETTINGS_APPLICATION, SETTINGS_ORGANIZATION
from ..app_state.examples import EXAMPLES_DIR, ExampleCatalog, examples_menu_tree  # noqa: F401 (re-exported)
from ..app_state.examples import is_example_file
from ..model.expressions import error_message
from ..viz.curve_figure import PlotStyle

SETTINGS_PATH_ENV = 'OPEN_SOL_WEB_SETTINGS'   # optional override of the settings file path (tests, portable setups)

RECENT_FILES = 'recent_files'                 # [absolute model paths], newest first (gui.helpers key; saved)
MAX_RECENT_FILES = 10                         # gui.helpers.MAX_RECENT_FILES
WINDOWS = 'web_windows'                       # {pid: {url, port, model, started}} of the running servers (saved)
LAST_DIRECTORY = 'last_directory'             # last folder used for any file (gui.helpers last folder)
DIRECTORIES = 'directories'                   # {kind: last folder used for that kind of file}
DIRECTORY_KINDS = ('model', 'run', 'export', 'import')
PLOT_STYLE_KEYS = ('curve_plot_style', 'canvas_plot_style')   # gui PlotPanel style keys: ONE PlotStyle each
LAYOUT = 'layout'                             # {panel or splitter name: size or [sizes]} (front-end units)
THEME = 'theme'                               # 'system' | 'light' | 'dark' (saved: the user asked it be kept)
FRONT_TABS = 'front_tabs'                     # {area: id of the panel last brought to the front there}
CANVAS_PLAY_AFTER_RUN = 'canvas_play_after_run'  # the model canvas plays its field's animation once after a run
THEMES = ('system', 'light', 'dark')
_MAX_LAYOUT_SIZES = 16

_STYLE_FIELDS = {style_field.name: style_field for style_field in fields(PlotStyle)}
_STYLE_DEFAULTS = PlotStyle().to_dict()
_REPLACE_RETRIES = 20          # Windows: os.replace / open fail while another process has the file open
_REPLACE_RETRY_SECONDS = 0.05


def default_settings_path() -> Path:
    """<user config directory>/<organisation>/<application>.json (SETTINGS_PATH_ENV overrides it)."""
    override = os.environ.get(SETTINGS_PATH_ENV)
    if override:
        return Path(override).expanduser()
    if sys.platform == 'win32':
        base = os.environ.get('APPDATA') or os.path.join(os.path.expanduser('~'), 'AppData', 'Roaming')
    elif sys.platform == 'darwin':
        base = os.path.join(os.path.expanduser('~'), 'Library', 'Application Support')
    else:
        base = os.environ.get('XDG_CONFIG_HOME') or os.path.join(os.path.expanduser('~'), '.config')
    return Path(base) / SETTINGS_ORGANIZATION / f'{SETTINGS_APPLICATION}.json'


# ---- value checks: each returns the normalised value or raises ValueError ----
def _check_str(key, value):
    if not isinstance(value, str):
        raise ValueError(f'setting {key!r} must be a string, not {type(value).__name__}')
    return value


def _check_recent_files(key, value):
    if not isinstance(value, list):
        raise ValueError(f'setting {key!r} must be a list of file paths')
    listed, seen = [], set()
    for path in value:
        path = os.path.abspath(_check_str(key, path))
        if os.path.normcase(path) not in seen:
            seen.add(os.path.normcase(path))
            listed.append(path)
    return listed[:MAX_RECENT_FILES]


def _check_directories(key, value):
    if not isinstance(value, dict):
        raise ValueError(f'setting {key!r} must be an object {{kind: folder}}')
    for kind, folder in value.items():
        _check_kind(kind)
        _check_str(f'{key}.{kind}', folder)
    return dict(value)


def _check_layout(key, value):
    if not isinstance(value, dict):
        raise ValueError(f'setting {key!r} must be an object {{panel: size or [sizes]}}')
    for name, sizes in value.items():
        numbers = sizes if isinstance(sizes, list) else [sizes]
        if (isinstance(sizes, list) and not 1 <= len(sizes) <= _MAX_LAYOUT_SIZES) or not all(
                isinstance(size, (int, float)) and not isinstance(size, bool) and math.isfinite(size) and size >= 0
                for size in numbers):
            raise ValueError(f'layout {name!r}: expected a size >= 0 or a list of 1 to {_MAX_LAYOUT_SIZES} sizes, '
                             f'got {sizes!r}')
    return dict(value)


def _check_windows(key, value):
    if not isinstance(value, dict):
        raise ValueError(f'setting {key!r} must be an object {{pid: window}}')
    for pid, window in value.items():
        if not pid.isdigit() or not isinstance(window, dict) or not isinstance(window.get('url'), str) \
                or not isinstance(window.get('port'), int):
            raise ValueError(f'{key}: entry {pid!r} must be {{url, port, model, started}} under a process id, got '
                             f'{window!r}')
    return dict(value)


def _check_bool(key, value):
    if not isinstance(value, bool):
        raise ValueError(f'setting {key!r} must be true or false, not {value!r}')
    return value


def _check_theme(key, value):
    if value not in THEMES:
        raise ValueError(f'setting {key!r} must be one of {", ".join(THEMES)}, not {value!r}')
    return value


def _check_front_tabs(key, value):
    if not isinstance(value, dict):
        raise ValueError(f'setting {key!r} must be an object {{area: panel id}}')
    for area, panel in value.items():
        _check_str(f'{key}.{area}', panel)
    return dict(value)


def _check_style_entries(key, value):
    """Strict check of PlotStyle fields (a POST): unknown field, wrong type, non-finite number or a value outside the
    field's choices raise (PlotStyle.from_dict would silently keep the default)."""
    if not isinstance(value, dict):
        raise ValueError(f'setting {key!r} must be an object of PlotStyle fields')
    for name, entry in value.items():
        if name not in _STYLE_FIELDS:
            raise ValueError(f'{key}: unknown plot style field {name!r} (known: {", ".join(_STYLE_FIELDS)})')
        if entry is None:
            continue
        default = _STYLE_DEFAULTS[name]
        if isinstance(default, bool):
            valid = isinstance(entry, bool)
        elif isinstance(default, (int, float)):
            valid = (isinstance(entry, (int, float)) and not isinstance(entry, bool) and math.isfinite(entry)
                     and (not isinstance(default, int) or float(entry).is_integer()))
        else:
            valid = isinstance(entry, str)
        if not valid or getattr(PlotStyle.from_dict({name: entry}), name) != type(default)(entry):
            raise ValueError(f'{key}: invalid value {entry!r} for plot style field {name!r} '
                             f'(default {default!r})')
    return dict(value)


@dataclass(frozen=True)
class Setting:
    """One known key: default (a fresh copy per read), check (key, value) -> normalised value, merge: dict entries
    of a set() merge into the stored dict instead of replacing it, saved: kept in the file (else this process only)."""
    default: object
    check: object
    merge: bool = False
    saved: bool = False

    def default_value(self):
        return json.loads(json.dumps(self.default))


SETTINGS = {RECENT_FILES: Setting([], _check_recent_files, saved=True),
            WINDOWS: Setting({}, _check_windows, merge=True, saved=True),
            LAST_DIRECTORY: Setting('', _check_str),
            DIRECTORIES: Setting({}, _check_directories, merge=True),
            LAYOUT: Setting({}, _check_layout, merge=True),
            THEME: Setting('system', _check_theme, saved=True),
            FRONT_TABS: Setting({}, _check_front_tabs, merge=True),
            CANVAS_PLAY_AFTER_RUN: Setting(True, _check_bool),
            **{key: Setting({}, _check_style_entries, merge=True) for key in PLOT_STYLE_KEYS}}


def _check_key(key):
    if not isinstance(key, str) or key not in SETTINGS:
        raise ValueError(f'unknown setting {key!r} (known: {", ".join(SETTINGS)})')
    return SETTINGS[key]


def _check_kind(kind):
    if kind not in DIRECTORY_KINDS:
        raise ValueError(f'unknown directory kind {kind!r} (known: {", ".join(DIRECTORY_KINDS)})')
    return kind


# ---- inter-process lock ----
if sys.platform == 'win32':
    import msvcrt

    def _lock_file(fd):
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)    # retries for ~10 s, then OSError

    def _unlock_file(fd):
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock_file(fd):
        fcntl.flock(fd, fcntl.LOCK_EX)

    def _unlock_file(fd):
        fcntl.flock(fd, fcntl.LOCK_UN)


def _retry_on_windows_sharing(operation):
    """operation(); on Windows a PermissionError (the file is open in another process at that moment) is retried."""
    for attempt in range(_REPLACE_RETRIES):
        try:
            return operation()
        except PermissionError:
            if sys.platform != 'win32' or attempt == _REPLACE_RETRIES - 1:
                raise
            time.sleep(_REPLACE_RETRY_SECONDS)


class AppSettings:
    """The settings of this process (thread-safe): saved keys in the file shared by every browser-GUI process, the
    others in memory. File reads use the parsed file while its (mtime, size, inode) is unchanged, so another window's
    write shows up on the next read."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else default_settings_path()
        self._lock_path = self.path.with_name(self.path.name + '.lock')
        self._thread_lock = threading.RLock()
        self._cached = (None, {})          # (file version, parsed object)
        self._process_values = {}          # keys not saved: {key: value} of this process, absent = default
        self._process_lock = threading.RLock()   # their own lock: never waits for file I/O (callable under doc_lock)

    # ---- raw file ----
    def _read_file(self) -> dict:
        """The stored object ({} when there is no file); a file that is no JSON object raises (delete or fix it)."""
        with self._thread_lock:
            try:
                stat = self.path.stat()
            except FileNotFoundError:
                return {}
            version = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            if self._cached[0] != version:
                text = _retry_on_windows_sharing(lambda: self.path.read_text(encoding='utf-8'))
                try:
                    data = json.loads(text) if text.strip() else {}
                except ValueError as exc:
                    raise ValueError(f'settings file {self.path} is not valid JSON ({error_message(exc)}): fix or '
                                     'delete it') from exc
                if not isinstance(data, dict):
                    raise ValueError(f'settings file {self.path} does not hold a JSON object: fix or delete it')
                self._cached = (version, data)
            return self._cached[1]

    def _write_file(self, data):
        """Atomic replace (temp file in the same folder, fsync, os.replace); call with the lock held."""
        descriptor, temporary = tempfile.mkstemp(prefix=self.path.name + '.', suffix='.tmp', dir=self.path.parent)
        try:
            with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
                json.dump(data, file, indent=1, sort_keys=True)
                file.flush()
                os.fsync(file.fileno())
            _retry_on_windows_sharing(lambda: os.replace(temporary, self.path))
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    @contextmanager
    def _locked(self):
        """Thread lock + exclusive lock on <file>.lock (never on the settings file itself: os.replace swaps it)."""
        with self._thread_lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                _lock_file(descriptor)
                try:
                    yield
                finally:
                    _unlock_file(descriptor)
            finally:
                os.close(descriptor)

    # ---- typed access ----
    def _stored(self, data, key):
        """Value of key from the parsed file or the process values: the default when absent; plot styles as complete
        PlotStyle dicts through PlotStyle.from_dict; any other stored value must pass its check (a hand-edited file
        fails loudly)."""
        setting = _check_key(key)
        if key in PLOT_STYLE_KEYS:
            stored = data.get(key)
            return PlotStyle.from_dict(stored if isinstance(stored, dict) else {}).to_dict()
        if key not in data or data[key] is None:
            return setting.default_value()
        try:
            return setting.check(key, data[key])
        except ValueError as exc:
            raise ValueError(f'settings file {self.path}: {error_message(exc)} (fix or delete it)') from exc

    def get(self, key):
        if not _check_key(key).saved:
            with self._process_lock:
                return self._stored(self._process_values, key)
        return self._stored(self._read_file(), key)

    def get_all(self) -> dict:
        return {key: self.get(key) for key in SETTINGS}

    def update(self, key, change):
        """new = change(current value of key), checked and stored; returns the stored value. A saved key is written
        under the file lock after re-reading the file (another window's writes to other keys survive)."""
        setting = _check_key(key)
        if not setting.saved:
            with self._process_lock:
                new = change(self._stored(self._process_values, key))
                if new is None:
                    self._process_values.pop(key, None)
                else:
                    self._process_values[key] = setting.check(key, new)
                return self._stored(self._process_values, key)
        with self._locked():
            data = dict(self._read_file())
            new = change(self._stored(data, key))
            if new is None:
                data.pop(key, None)
            else:
                data[key] = setting.check(key, new)
            self._write_file(data)
            self._cached = (None, {})
            return self._stored(data, key)

    def set(self, key, value):
        """Replace a key's value (None: back to its default); dict-valued keys merge per entry, a None entry removes
        it (a plot style field back to its default)."""
        setting = _check_key(key)
        if value is None or not setting.merge:
            return self.update(key, lambda _current: value)
        setting.check(key, {name: entry for name, entry in _require_dict(key, value).items() if entry is not None})

        def merged(current):
            stored = dict(current) if key not in PLOT_STYLE_KEYS else {
                name: entry for name, entry in current.items() if entry != _STYLE_DEFAULTS[name]}
            for name, entry in value.items():
                if entry is None:
                    stored.pop(name, None)
                else:
                    stored[name] = entry
            return stored
        return self.update(key, merged)

    # ---- recent files (gui.main_window._recent_files / _add_recent_file) ----
    def recent_files(self) -> list:
        return self.get(RECENT_FILES)

    def add_recent_file(self, path) -> list:
        path = os.path.abspath(path)
        return self.update(RECENT_FILES, lambda current: [path] + current)   # the check drops the older duplicate

    def remove_recent_file(self, path) -> list:
        path = os.path.normcase(os.path.abspath(path))
        return self.update(RECENT_FILES, lambda current: [recent for recent in current
                                                          if os.path.normcase(recent) != path])

    # ---- file dialog folders (gui.helpers.start_directory / remember_directory) ----
    def start_directory(self, kind='model', document_path=None) -> tuple:
        """(folder, source): the open model file's folder ('model'), else the folder this process last used for this
        kind of file ('kind') or any file ('last'), else the newest recent model's folder ('recent'; examples skipped),
        else the home folder ('home'). Folders that no longer exist are skipped (a browser file picker cannot open
        them)."""
        _check_kind(kind)
        if document_path:
            return os.path.dirname(os.path.abspath(document_path)), 'model'
        candidates = [(self.get(DIRECTORIES).get(kind, ''), 'kind'), (self.get(LAST_DIRECTORY), 'last')]
        candidates += [(os.path.dirname(path), 'recent') for path in self.recent_files() if not is_example_file(path)]
        for folder, source in candidates:
            if folder and os.path.isdir(folder):
                return folder, source
        return os.path.expanduser('~'), 'home'

    def remember_directory(self, path, kind='model') -> str:
        """Remember (this process) the folder holding `path` (a file, or a run directory: its parent) for `kind` and
        as the last folder used; returns the folder. Memory only: callable on any thread, also under doc_lock."""
        _check_kind(kind)
        folder = os.path.dirname(os.path.abspath(path))
        with self._process_lock:           # RLock: both writes in one go
            self.set(DIRECTORIES, {kind: folder})
            self.set(LAST_DIRECTORY, folder)
        return folder

    # ---- plot styles (gui.plot_controls._SharedPlotStyle: ONE PlotStyle per key, shared by every plot) ----
    def plot_style(self, key) -> PlotStyle:
        if key not in PLOT_STYLE_KEYS:
            raise ValueError(f'unknown plot style key {key!r} (known: {", ".join(PLOT_STYLE_KEYS)})')
        return PlotStyle.from_dict(self.get(key))


def _require_dict(key, value):
    if not isinstance(value, dict):
        raise ValueError(f'setting {key!r} must be an object')
    return value
