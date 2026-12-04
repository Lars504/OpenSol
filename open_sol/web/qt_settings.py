"""One-time import of the Qt GUI's QSettings into the browser GUI's settings file (app_settings), without Qt.

QSettings('open_sol', 'open_sol') is stored natively: on Linux / other Unix an INI file,
$XDG_CONFIG_HOME/open_sol/open_sol.conf (default ~/.config/open_sol/open_sol.conf), read here; on Windows the registry
(HKEY_CURRENT_USER\\Software\\open_sol\\open_sol) and on macOS a plist (~/Library/Preferences/com.open-sol.open_sol.plist):
not read (no import there). The browser GUI's file is app_settings.default_settings_path() (open_sol.json next to the
INI file on Linux).

Imported keys, each only while the JSON file does not hold it yet: recent_files, last_directory, curve_plot_style /
canvas_plot_style (PlotStyle JSON text: its fields that differ from the defaults). main_window/geometry and
main_window/state are Qt byte blobs of the dock layout: not imported. The import runs once per settings file (the
QT_SETTINGS_IMPORTED key marks it, also when there was nothing to import), and not when OPEN_SOL_WEB_SETTINGS points
elsewhere (a test or portable store)."""
import json
import os
import sys
from pathlib import Path

from ..app_state.defaults import SETTINGS_APPLICATION, SETTINGS_ORGANIZATION
from ..model.expressions import error_message
from ..viz.curve_figure import PlotStyle
from .app_settings import (LAST_DIRECTORY, PLOT_STYLE_KEYS, QT_SETTINGS_IMPORTED, RECENT_FILES, SETTINGS_PATH_ENV)

_GENERAL = 'General'      # QSettings' INI section of top-level keys
_ESCAPES = {'a': '\a', 'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t', 'v': '\v', '"': '"', "'": "'",
            '\\': '\\', '?': '?', ';': ';', ',': ',', '=': '=', '#': '#'}
_HEX_DIGITS = frozenset('0123456789abcdefABCDEF')
_OCTAL_DIGITS = frozenset('01234567')
NOT_MIGRATED = object()   # a value of a type the browser GUI cannot use (@ByteArray, @Variant, @Rect, ...)


def qt_settings_path():
    """The Qt GUI's INI file on this platform, None where QSettings uses the registry (Windows) or a plist (macOS)."""
    if sys.platform in ('win32', 'darwin'):
        return None
    base = os.environ.get('XDG_CONFIG_HOME') or os.path.join(os.path.expanduser('~'), '.config')
    return Path(base) / SETTINGS_ORGANIZATION / f'{SETTINGS_APPLICATION}.conf'


# ---- QSettings INI format (QSettingsPrivate::iniUnescapedStringList / stringToVariant) ----
def read_ini(text) -> dict:
    """{key: value} of a QSettings INI file: top-level keys ([General]) by name, others as 'section/key'. A value is
    a str, a list of str (unquoted commas), None (@Invalid(): e.g. an empty list) or NOT_MIGRATED. Comment lines
    (';' / '#'), line continuations ('\\' at the end) and percent-encoded key characters are handled."""
    values, section = {}, ''
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        while line.endswith('\\') and not line.endswith('\\\\') and index < len(lines):   # continued value
            line = line[:-1] + lines[index].lstrip()
            index += 1
        stripped = line.strip()
        if not stripped or stripped[0] in ';#':
            continue
        if stripped.startswith('[') and stripped.endswith(']'):
            section = _unescape_key(stripped[1:-1].strip())
            continue
        if '=' not in stripped:
            raise ValueError(f'QSettings INI line without "=": {stripped!r}')
        key, raw = stripped.split('=', 1)
        key = _unescape_key(key.strip())
        full_key = key if section in ('', _GENERAL) else f'{section}/{key}'
        values[full_key] = _value(_unescaped_list(raw.strip()))
    return values


def _unescape_key(text) -> str:
    """%XX / %UXXXX key escapes (QSettingsPrivate::iniUnescapedKey)."""
    out, i = [], 0
    while i < len(text):
        if text[i] == '%' and text[i + 1:i + 2] == 'U' and len(text) >= i + 6:
            out.append(chr(int(text[i + 2:i + 6], 16)))
            i += 6
        elif text[i] == '%' and len(text) >= i + 3:
            out.append(chr(int(text[i + 1:i + 3], 16)))
            i += 3
        else:
            out.append(text[i])
            i += 1
    return ''.join(out)


def _unescaped_list(raw):
    """(items, is_list): the raw value split at unquoted commas, quotes removed, backslash escapes decoded;
    whitespace around an item is dropped unless quoted or escaped."""
    items, is_list, quoted, i = [], False, False, 0
    current, kept = [], 0        # kept: length of current that is quoted / escaped text (never trimmed)

    def literal(text):
        nonlocal kept
        current.append(text)
        kept = len(current)

    def finish():
        while len(current) > kept and current[-1].isspace():
            current.pop()
        items.append(''.join(current))

    while i < len(raw):
        char = raw[i]
        if char == '\\' and i + 1 < len(raw):
            following = raw[i + 1]
            if following == 'x':
                j = i + 2
                while j < len(raw) and raw[j] in _HEX_DIGITS:
                    j += 1
                if j == i + 2:
                    raise ValueError(f'QSettings INI value: \\x without hex digits in {raw!r}')
                literal(chr(int(raw[i + 2:j], 16)))
                i = j
                continue
            if following in _OCTAL_DIGITS:
                j = i + 1
                while j < len(raw) and j < i + 4 and raw[j] in _OCTAL_DIGITS:
                    j += 1
                literal(chr(int(raw[i + 1:j], 8)))
                i = j
                continue
            if following not in _ESCAPES:
                raise ValueError(f'QSettings INI value: unknown escape \\{following} in {raw!r}')
            literal(_ESCAPES[following])
            i += 2
            continue
        if char == '"':
            quoted = not quoted
            kept = len(current)
        elif char == ',' and not quoted:
            finish()
            current, kept, is_list = [], 0, True
        elif quoted:
            literal(char)
        elif not char.isspace() or current:
            current.append(char)
            if not char.isspace():
                kept = len(current)
        i += 1
    if quoted:
        raise ValueError(f'QSettings INI value: unterminated quote in {raw!r}')
    finish()
    return items, is_list


def _value(parsed):
    items, is_list = parsed
    if is_list:
        return [_variant(item) for item in items]
    return _variant(items[0])


def _variant(text):
    """QSettingsPrivate::stringToVariant: '@@' escapes a leading '@', '@Invalid()' is no value, other '@Type(...)'
    values are Qt types (not migrated)."""
    if text.startswith('@@'):
        return text[1:]
    if text == '@Invalid()':
        return None
    if text.startswith('@') and text.endswith(')') and '(' in text:
        return NOT_MIGRATED
    return text


# ---- the import ----
def import_qt_settings(app_settings, path=None):
    """Copy the portable QSettings keys into app_settings once (see the module docstring); returns the status text
    (None: nothing done). Skipped while OPEN_SOL_WEB_SETTINGS is set unless `path` is given."""
    if path is None and os.environ.get(SETTINGS_PATH_ENV):
        return None
    path = qt_settings_path() if path is None else Path(path)
    if app_settings.get(QT_SETTINGS_IMPORTED):
        return None
    imported, problem = [], None
    if path is not None and path.is_file():
        try:
            values = read_ini(path.read_text(encoding='utf-8'))
            imported = _store(app_settings, values)
        except (OSError, ValueError) as exc:
            problem = f'The Qt GUI settings ({path}) were not imported: {error_message(exc)}'
    app_settings.set(QT_SETTINGS_IMPORTED, True)
    if problem:
        return problem
    return f'Imported the Qt GUI settings ({", ".join(imported)}) from {path}' if imported else None


def _store(app_settings, values) -> list:
    """Write each portable key the JSON file lacks; returns the keys written."""
    present = app_settings.stored_keys()
    imported = []
    recent = values.get('recent_files')
    if RECENT_FILES not in present and recent is not None:
        files = [recent] if isinstance(recent, str) else [item for item in recent if isinstance(item, str)]
        files = [file for file in files if file]
        if files:
            app_settings.set(RECENT_FILES, files)
            imported.append(RECENT_FILES)
    folder = values.get('last_directory')
    if LAST_DIRECTORY not in present and isinstance(folder, str) and folder:
        app_settings.set(LAST_DIRECTORY, folder)
        imported.append(LAST_DIRECTORY)
    defaults = PlotStyle().to_dict()
    for key in PLOT_STYLE_KEYS:
        text = values.get(key)
        if key in present or not isinstance(text, str) or not text:
            continue
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError(f'{key} is no JSON object')
        changed = {name: value for name, value in PlotStyle.from_dict(data).to_dict().items()
                   if value != defaults[name]}
        if changed:
            app_settings.set(key, changed)
            imported.append(key)
    return imported
