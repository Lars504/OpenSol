"""Other windows and Quit of the browser GUI (gui.main_window: launch_window, New window / Open in new window /
Duplicate in new window, closeEvent). One browser window = one server process, as one Qt window = one process: its own
document, worker, GPU session and graphics card memory budget (gpu_memory.set_budget is per process), so computing in
two windows at once shares the card (file_rules.WINDOW_TIP).

A new window is `python -m open_sol.web [model | --copy ... | --new-window] --no-browser --host <this host> --port 0
[--window-log <its output file>]` (the package root first on its PYTHONPATH, as launch_window): it registers itself in
the settings file's `web_windows` key ({pid: {url, port, model, started}}, app_settings.WINDOWS; announce / withdraw
below, called by web.app) and this server answers with its URL once it is there, so the page sends its pre-opened tab
to it (a tab opened after an await is blocked as a popup). Through an ssh tunnel each window's port needs its own
forward.

Routes:
  GET  /api/windows                 {windows: [{pid, url, port, model, started, current}], note, window_tip}: the
                                    running windows (entries of dead processes are dropped)
  POST /api/windows/new {mode: 'new' | 'open' | 'duplicate', path}   -> {url, pid}: start a window (open: the model
                                    file `path`, also a recent file; duplicate: this model with its unsaved edits as
                                    an untitled copy, through file_rules.write_window_copy); refused (400,
                                    WindowStartError) when it does not start, with the end of its output, or when the
                                    copy cannot be written (the page shows Qt's '<title> failed' dialog)
  GET  /api/about                   {title, html, whats_this_tip}: Help > About (app_state.defaults.about_html)
                                    and the What's this tip
  POST /api/shutdown {force}        Quit: stop the job, wait for the worker (SSE `shutdown` {state: 'waiting' |
                                    'stopped', text}), then stop the server (web.app exits); force: end the process
                                    at once (unsaved changes are lost), as Qt's Force quit.
"""
import contextlib
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .. import __version__
from ..app_state.defaults import ABOUT_TITLE, WHATS_THIS_TIP, about_html
from ..app_state.file_rules import WINDOW_TIP, copy_arguments, write_window_copy
from ..app_state.run_status import QUIT_WAIT_TEXT
from ..core.local_data import local_data_folder
from ..model.expressions import error_message
from .app_settings import WINDOWS

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]   # folder holding the open_sol package
WINDOW_START_TIMEOUT_S = 60.0       # imports + worker start-up of the new process
_START_POLL_S = 0.2
_WORKER_POLL_S = 0.25
_LOG_TAIL_BYTES = 4000
_PID_START_SLACK_S = 2.0            # process start (clock-tick rounded) vs its registry 'started' (after imports)
WINDOWS_NOTE = ('Each window is its own process' + WINDOW_TIP.replace(';', ':', 1) + '.')


class WindowStartError(ValueError):
    """A window that did not start (a user-facing refusal: server USER_ERRORS -> 400 {error})."""


def _alive(pid, started=None) -> bool:
    """Whether the window registered under pid (at time `started`) still runs."""
    if pid == os.getpid():
        return True
    if sys.platform == 'win32':
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return _linux_process_matches(pid, started)


def _linux_process_matches(pid, started) -> bool:
    """Linux /proc check of a live pid: False for a zombie (a quit window not reaped yet) or a process that started
    after the entry was registered (the pid was reused); True where /proc cannot tell."""
    try:
        with open(f'/proc/{pid}/stat', 'rb') as handle:
            fields = handle.read().rsplit(b')', 1)[1].split()   # after the command name (it may hold spaces)
        with open('/proc/stat', 'rb') as handle:
            boot = next(float(line.split()[1]) for line in handle if line.startswith(b'btime '))
    except FileNotFoundError:
        return not os.path.isdir('/proc/self')   # vanished meanwhile (else no /proc, e.g. macOS: the pid test alone)
    except (OSError, StopIteration, IndexError, ValueError):
        return True
    if fields[0] == b'Z':
        return False
    if started is None:
        return True
    start = boot + int(fields[19]) / os.sysconf('SC_CLK_TCK')   # field 22 (starttime): ticks since boot
    return start <= float(started) + _PID_START_SLACK_S


# ---- registry (this process's own entry) ----
def announce(app, server):
    """Register this server (web.app, once it listens) in the window registry."""
    with app.doc_lock:
        path = app.document.path or ''
    app.app_settings.set(WINDOWS, {str(os.getpid()): {'url': server.url, 'port': int(server.server_address[1]),
                                                      'model': path, 'started': time.time()}})
    app.window_url = server.url


def withdraw(app):
    """Drop this server's registry entry (web.app at exit)."""
    app.app_settings.set(WINDOWS, {str(os.getpid()): None})


def _update_model(app, data, _job):
    """Keep this window's registry entry naming its model file (dirty event: path changes)."""
    url = getattr(app, 'window_url', None)
    entry = app.app_settings.get(WINDOWS).get(str(os.getpid()))
    if url is None or entry is None or entry.get('model') == data['path']:
        return
    app.app_settings.set(WINDOWS, {str(os.getpid()): {**entry, 'model': data['path']}})


def running_windows(app) -> list:
    stored = app.app_settings.get(WINDOWS)
    dead = {pid: None for pid, entry in stored.items() if not _alive(int(pid), entry.get('started'))}
    if dead:
        app.app_settings.set(WINDOWS, dead)
    return [{'pid': int(pid), **entry, 'current': int(pid) == os.getpid()}
            for pid, entry in sorted(stored.items(), key=lambda item: item[1].get('started', 0)) if pid not in dead]


# ---- new windows ----
def _launch(app, arguments) -> dict:
    """Start a server process with `arguments`; {url, pid} once it registered. WindowStartError when it exits or
    does not register within WINDOW_START_TIMEOUT_S (its output, kept in a log file, ends the message). The log file
    (local_data/window_logs/open_sol_web_window_*.log) holds the window's whole output; the window deletes it
    at a clean exit (--window-log, not on Windows), so it stays after a crash, a failed start or Force quit."""
    if not sys.executable:
        raise RuntimeError('the Python interpreter path is unknown (sys.executable is empty)')
    server = getattr(app, 'http_server', None)
    if server is None:
        raise RuntimeError('no HTTP server is attached to this app (web.app sets app.http_server)')
    environment = dict(os.environ)
    environment['PYTHONPATH'] = os.pathsep.join(part for part in (str(_PACKAGE_ROOT), environment.get('PYTHONPATH', ''))
                                                if part)
    log_folder = local_data_folder('window_logs')
    os.makedirs(log_folder, exist_ok=True)
    descriptor, log_path = tempfile.mkstemp(prefix='open_sol_web_window_', suffix='.log', dir=log_folder)
    host = server.server_address[0]
    command = [sys.executable, '-m', 'open_sol.web', *arguments, '--no-browser', '--host', host, '--port', '0']
    if sys.platform != 'win32':   # the window deletes its log at a clean exit (Windows cannot delete an open file)
        command += ['--window-log', log_path]
    detach = ({'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
              if sys.platform == 'win32' else {'start_new_session': True})
    with os.fdopen(descriptor, 'wb') as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=os.getcwd(), env=environment, **detach)
    app.child_processes.append(process)
    deadline = time.monotonic() + WINDOW_START_TIMEOUT_S
    while time.monotonic() < deadline:
        entry = app.app_settings.get(WINDOWS).get(str(process.pid))
        if entry is not None:
            return {'url': entry['url'], 'pid': process.pid}
        if process.poll() is not None:
            raise WindowStartError(f'the new window exited (code {process.returncode}): {_tail(log_path)}')
        time.sleep(_START_POLL_S)
    raise WindowStartError(f'the new window did not start within {WINDOW_START_TIMEOUT_S:g} s (it keeps starting; '
                           f'its output: {log_path})')


def _tail(path) -> str:
    with open(path, 'rb') as handle:
        handle.seek(0, os.SEEK_END)
        handle.seek(max(0, handle.tell() - _LOG_TAIL_BYTES))
        return handle.read().decode('utf-8', 'replace').strip() or '(no output)'


def _reap(app):
    app.child_processes = [process for process in app.child_processes if process.poll() is None]


# ---- quit ----
def _close(app):
    """Stop the job, wait for the worker to stop (polling, as Qt's _WorkerWaitDialog), then stop the HTTP server."""
    with app.doc_lock:
        app.pump.stop()
    if not app.pump.shutdown(timeout=_WORKER_POLL_S):
        app.broadcast('shutdown', {'state': 'waiting', 'text': QUIT_WAIT_TEXT})
        while not app.pump.shutdown(timeout=_WORKER_POLL_S):
            pass
    app.broadcast('shutdown', {'state': 'stopped', 'text': 'open_sol has stopped: close this tab.'})
    app.http_server.shutdown()


def register(app):
    app.child_processes = []          # Popen of the windows this one started (reaped by GET /api/windows)
    app.shutting_down = False
    app.on_event('dirty', lambda data, job: _update_model(app, data, job))

    def windows(_app, _req):
        _reap(app)
        return {'windows': running_windows(app), 'note': WINDOWS_NOTE, 'window_tip': WINDOW_TIP}

    def new_window(_app, req):
        body = req.json if isinstance(req.json, dict) else {}
        mode = body.get('mode')
        if mode == 'new':
            return _launch(app, ['--new-window'])   # the first example, not the last opened model (web.app)
        if mode == 'open':
            path = os.path.abspath(os.path.expanduser(str(body.get('path') or '')))
            if not os.path.isfile(path):
                raise WindowStartError(f'no model file {path}')
            started = _launch(app, [path])
            app.app_settings.add_recent_file(path)
            app.app_settings.remember_directory(path, 'model')
            return started
        if mode == 'duplicate':
            with app.doc_lock:   # a copy: the file is written outside the lock
                name = os.path.basename(app.document.path) if app.document.path else 'Untitled'
                spec = app.document.spec.copy()
            try:
                copy_path = write_window_copy(spec, name)
            except (OSError, ValueError) as exc:
                raise WindowStartError(f'Could not write the model copy: {error_message(exc)}') from None
            try:
                return _launch(app, copy_arguments(copy_path, name, spec.source_folder))
            except BaseException:
                with contextlib.suppress(OSError):
                    os.remove(copy_path)   # the new process deletes it once read; it did not start
                raise
        raise ValueError(f"mode must be 'new', 'open' or 'duplicate', got {mode!r}")

    def shutdown(_app, req):
        if getattr(app, 'http_server', None) is None:
            raise RuntimeError('no HTTP server is attached to this app (web.app sets app.http_server)')
        if isinstance(req.json, dict) and req.json.get('force'):
            with contextlib.suppress(Exception):
                withdraw(app)
            threading.Timer(0.3, os._exit, args=(0,)).start()   # after the reply went out
            return {'state': 'force'}
        if not app.shutting_down:
            app.shutting_down = True
            threading.Thread(target=_close, args=(app,), name='open_sol-web-quit', daemon=True).start()
        return {'state': 'closing'}

    app.route('GET', '/api/about', lambda _app, _req: {'title': ABOUT_TITLE, 'html': about_html(__version__),
                                                       'whats_this_tip': WHATS_THIS_TIP}, exact=True)
    app.route('GET', '/api/windows', windows, exact=True)
    app.route('POST', '/api/windows/new', new_window, exact=True)
    app.route('POST', '/api/shutdown', shutdown, exact=True)
