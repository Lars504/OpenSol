"""Qt-free settings of the browser GUI (the QSettings of gui/ in a JSON file) and the Examples menu catalog.

AppSettings: one JSON object in the user config directory (<config>/<SETTINGS_ORGANIZATION>/<SETTINGS_APPLICATION>.json,
<config> = %APPDATA% / ~/Library/Application Support / $XDG_CONFIG_HOME or ~/.config). Several processes (one per
window, as the Qt GUI) share the file: every write takes an inter-process lock (<file>.lock), re-reads the file,
changes only its own key and replaces the file atomically (temp file + os.replace), so concurrent windows never drop
each other's keys. Keys and their rules: SETTINGS (unknown keys raise; keys of a newer version found in the file are
kept, not shown). Dict-valued keys (directories, plot styles, layout) merge per entry; a None entry / value resets it.

ExampleCatalog: Qt-free copy of gui/examples.py (gui is imported by nothing outside gui, and gui/__init__ imports
PySide6): raw JSON only, never load_model / validate. Change both together with examples/README.md "Naming";
examples_menu_tree builds MainWindow._populate_examples_menu's tree as JSON."""
import json
import math
import os
import re
import sys
import tempfile
import textwrap
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path

from ..model.expressions import error_message
from ..model.schema import instance_spaces, type_spaces
from ..viz.curve_figure import PlotStyle

# as gui.main_window SETTINGS_ORGANIZATION / SETTINGS_APPLICATION (the names app.main gives QSettings)
SETTINGS_ORGANIZATION = 'open_sol'
SETTINGS_APPLICATION = 'open_sol'
SETTINGS_PATH_ENV = 'OPEN_SOL_WEB_SETTINGS'   # optional override of the settings file path (tests, portable setups)

RECENT_FILES = 'recent_files'                 # [absolute model paths], newest first (gui.main_window key)
MAX_RECENT_FILES = 10                         # gui.main_window._MAX_RECENT_FILES
LAST_DIRECTORY = 'last_directory'             # last folder used for any file (gui.helpers._LAST_DIRECTORY_KEY)
DIRECTORIES = 'directories'                   # {kind: last folder used for that kind of file}
DIRECTORY_KINDS = ('model', 'run', 'export', 'import')
PLOT_STYLE_KEYS = ('curve_plot_style', 'canvas_plot_style')   # gui PlotPanel settings keys: ONE PlotStyle each
LAYOUT = 'layout'                             # {panel or splitter name: size or [sizes]} (front-end units)
THEME = 'theme'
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


def _check_theme(key, value):
    if value not in THEMES:
        raise ValueError(f'setting {key!r} must be one of {", ".join(THEMES)}, not {value!r}')
    return value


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
    of a set() merge into the stored dict instead of replacing it."""
    default: object
    check: object
    merge: bool = False

    def default_value(self):
        return json.loads(json.dumps(self.default))


SETTINGS = {RECENT_FILES: Setting([], _check_recent_files),
            LAST_DIRECTORY: Setting('', _check_str),
            DIRECTORIES: Setting({}, _check_directories, merge=True),
            LAYOUT: Setting({}, _check_layout, merge=True),
            THEME: Setting('system', _check_theme),
            **{key: Setting({}, _check_style_entries, merge=True) for key in PLOT_STYLE_KEYS}}


def _check_key(key):
    if key not in SETTINGS:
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
    """The settings file of this user (thread-safe; shared by every browser-GUI process). Reads use the parsed file
    while its (mtime, size, inode) is unchanged, so another window's write shows up on the next read."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else default_settings_path()
        self._lock_path = self.path.with_name(self.path.name + '.lock')
        self._thread_lock = threading.RLock()
        self._cached = (None, {})          # (file version, parsed object)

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
        """Value of key from the parsed file: the default when absent; plot styles as complete PlotStyle dicts through
        PlotStyle.from_dict (a stale field keeps its default, as the Qt GUI's _load_style); any other stored value
        must pass its check (a hand-edited file fails loudly)."""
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
        return self._stored(self._read_file(), key)

    def get_all(self) -> dict:
        data = self._read_file()
        return {key: self._stored(data, key) for key in SETTINGS}

    def update(self, key, change):
        """Under the lock: re-read the file, new = change(current value of key), check it, write; returns the stored
        value. The other keys stay as the file holds them (another window's writes survive)."""
        setting = _check_key(key)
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
        """(folder, source): the open model file's folder ('model'), else the last folder used for this kind of file
        ('kind'), else the last folder used for any file ('last'), else the home folder ('home'). Remembered folders
        that no longer exist are skipped (a browser file picker cannot open them; the Qt dialog falls back itself)."""
        _check_kind(kind)
        if document_path:
            return os.path.dirname(os.path.abspath(document_path)), 'model'
        data = self._read_file()
        for folder, source in ((self._stored(data, DIRECTORIES).get(kind, ''), 'kind'),
                               (self._stored(data, LAST_DIRECTORY), 'last')):
            if folder and os.path.isdir(folder):
                return folder, source
        return os.path.expanduser('~'), 'home'

    def remember_directory(self, path, kind='model') -> str:
        """Remember the folder holding `path` (a file, or a run directory: its parent) for `kind` and as the last
        folder used; returns the folder."""
        _check_kind(kind)
        folder = os.path.dirname(os.path.abspath(path))
        with self._thread_lock:            # RLock: both writes in one go for this process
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


# ---- Examples menu: Qt-free copy of gui/examples.py (keep both and examples/README.md "Naming" in step) ----
EXAMPLES_DIR = Path(__file__).resolve().parents[2] / 'examples'   # as gui.examples.EXAMPLES_DIR
_RUN_DIR_SUFFIX = '_out'
MULTIPHYSICS_FOLDER = 'multiphysics'
MULTIPHYSICS_LABEL = 'Multiphysics'
AXISYMMETRIC_LABEL = 'Axisymmetric'
SPHERICAL_LABEL = 'Spherical'
EXAMPLE_SPACES = {'1D': 'One-dimensional models (a line along x).',
                  '2D': 'Planar and cross-section models (the drawing is a plane of the 3D object).',
                  '3D': 'Three-dimensional models.',
                  AXISYMMETRIC_LABEL: 'Cylinder symmetry: the drawing is the (r, z) half-plane, rotated about its '
                                      'left edge.',
                  SPHERICAL_LABEL: "Spherical grid: the drawing is the (r, theta) half disc (Grid: Spherical in the domain "
                                   "settings), rotated about the polar axis."}
_FOLDER_LABELS = {'acoustics': 'Acoustics', 'em': 'Electromagnetics',
                  'fluid': 'Fluid flow', 'heat': 'Heat transfer', 'magnetic': 'Magnetic fields',
                  'mechanics': 'Solid mechanics', 'multiphysics': 'Multiphysics', 'potential': 'Electric potential',
                  'semiconductor': 'Semiconductor'}
_FOLDER_GROUP_PREFIXES = {'em': 'Electromagnetic Waves, '}
_BLOCK_START = re.compile(r'\s*(#|[-*+] |\d+[.)] |\||>|```|~~~)')
# Markdown inline markers dropped from the plain-text summary (gui uses Qt's renderer: forms.markdown_plain_text)
_MARKDOWN_LINK = re.compile(r'!?\[([^\]]*)\]\([^)]*\)')
_MARKDOWN_EMPHASIS = re.compile(r'(\*\*|__|\*|`)(?=\S)(.+?)(?<=\S)\1')


def _listed_folder(name):
    return not (name.endswith(_RUN_DIR_SUFFIX) or name.startswith('.'))


def _model_dimension(domain):
    if domain is None:
        return 2
    if not isinstance(domain, dict):
        return None
    if 'size_y' in domain and domain['size_y'] is None:
        return 1
    return 3 if domain.get('size_z') is not None else 2


def _summary_paragraph(description):
    for paragraph in re.split(r'\n\s*\n', description):
        lines = []
        for line in paragraph.splitlines():
            if _BLOCK_START.match(line):
                if lines:
                    break
                continue
            lines.append(line)
        if lines:
            return '\n'.join(lines)
    return ''


def markdown_plain_text(text):
    """Plain text of inline Markdown (links -> their text; emphasis and code markers dropped)."""
    text = _MARKDOWN_LINK.sub(r'\1', text)
    return _MARKDOWN_EMPHASIS.sub(r'\2', text)


@dataclass(frozen=True)
class ExampleModel:
    """As gui.examples.ExampleModel; summary() replaces its Qt rich-text tooltip."""
    path: Path
    relative_path: str
    title: str
    group: str
    n_physics_types: int
    space: str
    description: str = ''

    def summary(self, width=80, max_lines=2) -> str:
        """The description's summary as plain text, at most max_lines lines of width characters (cut at a word with
        ' …'), lines joined by '\\n' (the menu tooltip of gui.examples.ExampleModel.tooltip, path not included)."""
        lines = textwrap.wrap(' '.join(markdown_plain_text(_summary_paragraph(self.description)).split()), width)
        if len(lines) > max_lines:
            last = lines[max_lines - 1]
            if len(last) + 2 > width:
                cut = last.rfind(' ', 0, width - 1)
                last = last[:cut if cut > 0 else width - 2]
            lines = lines[:max_lines - 1] + [last + ' …']
        return '\n'.join(lines)


class ExampleCatalog:
    """As gui.examples.ExampleCatalog (each header read once per file version), plus a lock: server threads share
    it."""

    def __init__(self, registry, directory=EXAMPLES_DIR):
        self.registry = registry
        self.directory = Path(directory)
        self._read = {}
        self._lock = threading.Lock()

    def folders(self):
        if not self.directory.is_dir():
            return []
        names = [entry.name for entry in os.scandir(self.directory)
                 if entry.is_dir() and _listed_folder(entry.name) and self._model_files(Path(entry.path))]
        labelled = [(name, _FOLDER_LABELS.get(name, name.replace('_', ' ').capitalize())) for name in names]
        return sorted(labelled, key=lambda item: (item[0] == MULTIPHYSICS_FOLDER, item[1].casefold()))

    def scan(self, folder_name):
        """(ExampleModels of one folder in menu order, [(relative path, reason)] newly unreadable); raw JSON only,
        never load_model / validate (why: gui.examples.ExampleCatalog.scan)."""
        listed, newly_unreadable = [], []
        with self._lock:
            for path in self._model_files(self.directory / folder_name):
                try:
                    file_stat = path.stat()
                except OSError:
                    continue
                version = (file_stat.st_mtime_ns, file_stat.st_size)
                previous = self._read.get(path)
                if previous is not None and previous[0] == version:
                    example = previous[1]
                else:
                    example, reason = self._read_header(path)
                    if example is None:
                        newly_unreadable.append((self._relative(path), reason))
                self._read[path] = (version, example)
                if example is not None:
                    listed.append(example)
        space_rank = {space: rank for rank, space in enumerate(EXAMPLE_SPACES)}
        listed.sort(key=lambda example: (example.n_physics_types > 1, space_rank[example.space],
                                         example.n_physics_types, example.group.casefold(), example.title.casefold(),
                                         example.relative_path))
        return listed, newly_unreadable

    @staticmethod
    def _model_files(directory):
        if not directory.is_dir():
            return []
        model_paths = []
        for folder, subfolder_names, file_names in os.walk(directory):
            subfolder_names[:] = [name for name in subfolder_names if _listed_folder(name)]
            model_paths.extend(Path(folder) / name for name in file_names if name.endswith('.json'))
        return sorted(model_paths)

    def _relative(self, path):
        return path.relative_to(self.directory).as_posix()

    def _physics_label(self, type_name):
        try:
            return self.registry.physics_type(type_name).label
        except (KeyError, ValueError):
            return type_name

    def _model_space(self, domain, physics_list):
        dimension = _model_dimension(domain)
        if dimension is None:
            return None
        if dimension != 2:
            return f'{dimension}D'
        if isinstance(domain, dict) and domain.get('coordinates') == 'spherical':   # schema.COORDINATE_SPACES
            return SPHERICAL_LABEL
        shared = None
        for physics in physics_list:
            if not isinstance(physics, dict):
                continue
            try:
                physics_type = self.registry.physics_type(str(physics.get('type', '')))
            except (KeyError, ValueError):
                continue
            settings = physics.get('settings')
            values = ({param.name: param.default for param in physics_type.settings}
                      | (settings if isinstance(settings, dict) else {}))
            spaces = set(instance_spaces(physics_type, values) or type_spaces(physics_type)) - {'3d'}
            shared = spaces if shared is None else shared & spaces
        return AXISYMMETRIC_LABEL if shared == {'axisymmetric'} else '2D'

    def _read_header(self, path):
        try:
            model_dict = json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as exc:
            return None, error_message(exc)
        if not isinstance(model_dict, dict):
            return None, 'not a model file (the JSON top level is not an object)'
        physics_list = model_dict.get('physics') or []
        type_names = sorted({str(physics.get('type', '')) for physics in physics_list
                             if isinstance(physics, dict) and physics.get('type')})
        group = ' + '.join(self._physics_label(name) for name in type_names)
        prefix = _FOLDER_GROUP_PREFIXES.get(Path(self._relative(path)).parts[0], '')
        if len(type_names) == 1 and prefix and group.startswith(prefix):
            group = group[len(prefix)].upper() + group[len(prefix) + 1:]
        space = self._model_space(model_dict.get('domain'), physics_list)
        if space is None:
            return None, "not a model file ('domain' is not an object)"
        title = str(model_dict.get('title') or '').strip() or path.stem
        description = str(model_dict.get('description') or '').strip()
        return ExampleModel(path, self._relative(path), title, group, len(type_names), space, description), ''


def _menu(label, children, tooltip=''):
    return {'kind': 'menu', 'label': label, 'tooltip': tooltip, 'children': children}


def _example_spaces(examples):
    """A submenu per space present (EXAMPLE_SPACES order, even a single one), inside it the examples, folded into a
    submenu per physics type group when there are several (MainWindow._add_example_spaces / _add_example_groups)."""
    nodes = []
    for space, tooltip in EXAMPLE_SPACES.items():
        in_space = [example for example in examples if example.space == space]
        if not in_space:
            continue
        several_groups = len({example.group for example in in_space}) > 1
        children, group = [], None
        for example in in_space:
            if several_groups and example.group != group:
                group = example.group
                children.append(_menu(group, []))
            entry = {'kind': 'example', 'title': example.title, 'file': example.relative_path,
                     'path': str(example.path), 'summary': example.summary(),
                     'status_tip': f'Open the example {example.relative_path} as an untitled model'}
            (children[-1]['children'] if several_groups else children).append(entry)
        nodes.append(_menu(space, children, tooltip))
    return nodes


def example_folder_nodes(catalog, folder_name) -> tuple:
    """(menu nodes of one example folder, [{file, reason}] newly unreadable) as
    MainWindow._populate_example_folder_menu: single-physics spaces, then a separator and a Multiphysics submenu (the
    multiphysics folder: its spaces directly)."""
    examples, newly_unreadable = catalog.scan(folder_name)
    if folder_name == MULTIPHYSICS_FOLDER:
        nodes = _example_spaces(examples)
    else:
        single = [example for example in examples if example.n_physics_types <= 1]
        coupled = [example for example in examples if example.n_physics_types > 1]
        nodes = _example_spaces(single)
        if coupled:
            if single:
                nodes.append({'kind': 'separator'})
            nodes.append(_menu(MULTIPHYSICS_LABEL, _example_spaces(coupled), 'Models coupling several physics types'))
    if not examples:
        nodes.append({'kind': 'placeholder', 'label': '(no examples)',
                      'tooltip': f'Model files (*.json) in {catalog.directory / folder_name} are listed here; they '
                                 'are checked when opened.'})
    return nodes, [{'file': relative, 'reason': reason} for relative, reason in newly_unreadable]


def examples_menu_tree(catalog, folder_name=None) -> dict:
    """{'directory', 'children': menu nodes, 'unreadable': [{file, reason}] newly unreadable since the last scan}.
    Nodes: {'kind': 'menu', label, tooltip, children} / {'kind': 'example', title, file (POSIX path below examples/,
    as model_view.example_path takes), path, summary, status_tip} / {'kind': 'separator'} / {'kind': 'placeholder',
    label, tooltip}. folder_name: only that folder's nodes (a menu opened lazily), else every folder."""
    if folder_name is not None:
        if folder_name not in dict(catalog.folders()):
            raise ValueError(f'{folder_name!r} is no example folder of {catalog.directory}')
        children, unreadable = example_folder_nodes(catalog, folder_name)
        return {'directory': str(catalog.directory), 'children': children, 'unreadable': unreadable}
    children, unreadable = [], []
    folders = catalog.folders()
    for name, label in folders:
        if name == MULTIPHYSICS_FOLDER and children:
            children.append({'kind': 'separator'})
        folder_children, folder_unreadable = example_folder_nodes(catalog, name)
        children.append(_menu(label, folder_children) | {'folder': name})
        unreadable.extend(folder_unreadable)
    if not folders:
        children.append({'kind': 'placeholder', 'label': '(no example folders)',
                         'tooltip': f'Subfolders of {catalog.directory} with model files (*.json) are listed here.'})
    return {'directory': str(catalog.directory), 'children': children, 'unreadable': unreadable}
