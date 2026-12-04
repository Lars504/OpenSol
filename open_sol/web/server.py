"""Local HTTP server of the browser GUI: one ModelDocument and one BackendWorker per process (one browser window = one
server process, as one Qt window = one process); the browser is a thin view, every decision is made here.

Threading: request threads (ThreadingHTTPServer), the worker pump thread (worker_pump.WorkerPump) and the backend
worker thread. Every document access and every pump call holds `app.doc_lock` (one RLock: the document is not
thread-safe and its signal handlers run under it); handlers only queue SSE messages, never block on I/O.

Built-in protocol (the front end in static/ is written against it):
  GET  /                 static/index.html;  GET /static/<name>  files of open_sol/web/static (no traversal)
  GET  /events           Server-Sent Events `event: <type>\\ndata: <json>\\n\\n`, a keep-alive comment every 15 s:
                         document {section, version, selected}, notice {text}, issues {}, undo_state {can_undo,
                         can_redo, undo_text, redo_text}, dirty {dirty, path}, built {summary, current},
                         build_failed {error, traceback, issues, out_of_memory, build_memory, current}, progress
                         {Progress fields, current}, log {level, message}, study_started {current}, study_finished
                         {summary, current}, study_failed {error, traceback, out_of_memory, session_live,
                         build_memory, current}, live_frame {id, shape, dtype, meta, current} (bytes at /array/<id>),
                         live_results {results, current}, memory {MemoryStatus fields}, device {DeviceInfo fields},
                         run_state {built, running, paused, job}, sweep_step / sweep_value_done {event fields,
                         current}, error {message, traceback}. current = False: a job of a replaced document.
                         Extensions add: mesh_store {mesh} (mesh_api), scene_field {key} (scene_api), run_status /
                         status (run_api), shutdown (windows_api).
  GET  /api/state        {spec, tree (model_view.tree nodes), selected, node (model_view.node_dict: null for groups), geometry_group, issues,
                         can_undo, can_redo, undo_text, redo_text, dirty, path, version, run: {built, running, paused, job, results_current}, device, memory,
                         startup_errors, startup_notices}
  GET  /api/describe     model.describe.describe(as_dict=True) (?topic=<describe topic> for one topic)
  POST /api/command      {op, args} -> {ok: true, result} | {ok: false, error} (ops: COMMANDS below)
  GET  /api/files?dir=   {dir, parent, entries: [{name, is_dir, size, size_text, mtime}]} (hidden names skipped)
  GET  /array/<id>       raw little-endian C-order bytes (headers X-Array-Shape, X-Array-Dtype)
Arrays inside any JSON payload are {'$array': id, 'shape', 'dtype'} references (jsonify.ArrayStore), never lists.

Extension contract (modules open_sol.web.<name> for name in EXTENSIONS, each imported at start-up and given
`register(app)`; any failure, a missing module included, stops the start):
  app.route(method, path_prefix, handler): the longest matching prefix wins, over the built-in routes too;
      handler(app, req) with req.path, req.query (dict str -> str, first value), req.json (parsed body or None).
      Return a dict / list -> JSON 200, or a tuple (content_type, bytes); raising one of USER_ERRORS -> 400
      {ok: false, error}; any other exception -> 500 + an `error` SSE event.
  app.document (ModelDocument): every access under `with app.doc_lock:` (an RLock; document signal handlers run
      under it).
  app.worker_call(fn, *args, timeout=None): runs fn(session, *args) on the worker like WorkerBridge.call, blocks,
      returns its result or raises WorkerCallError (message + worker traceback); TimeoutError after timeout s.
      Never call it while holding doc_lock (RuntimeError: the pump needs the lock to deliver the result).
  app.broadcast(event_type, data_dict); app.store_array(ndarray) -> id (served at /array/<id>, LRU-bounded);
  app.bridge_state: results_spec, last_build_summary, last_study_summary (WorkerBridge's meaning and clearing rules).
  app.build_issues: (revision, [Issue]) of the last build (run_api): /api/state lists them with the document's issues
      while document.revision == revision (MainWindow._refresh_validation).
  app.document_generation: int bumped (under doc_lock) on every document replace (new / open; the ModelDocument
      object itself stays): read it under doc_lock before and after a worker_call to drop stale results.
  app.job_log: deque of (clock, level, message) of the log / error events since the last build / compute start;
      copy it under doc_lock.
  app.static_scripts: list of the extensions' static JS file names, informational only: index.html lists every
      script statically (nothing loads this list, so a script is never loaded twice); a new script goes there.
  app.on_event(event_type, fn): fn(data, job) after every broadcast of that type (pump events such as built /
      build_failed / study_finished / study_failed included, whether or not a browser is connected); job = the
      pump's current job kind at the broadcast ('build' | 'run' | None: a run job's Built comes while its study
      still runs). Run in order on one daemon thread (never delays exit): neither the pump thread nor under doc_lock
      (fn takes the lock itself and may worker_call, which waits while the worker runs a study); an exception goes
      to report_error.
"""
import collections
import importlib
import inspect
import json
import mimetypes
import os
import queue
import socket
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from ..app_state.defaults import DEFAULT_TEMPLATE
from ..app_state.document import ModelDocument
from ..app_state.tree import delete_current, select_geometry_range
from ..model.expressions import error_message
from ..model.schema import ISSUE_LEVELS, get_registry, with_gui_run_features
from ..model.templates import make_template
from . import model_view
from ..core.gpu_memory import format_bytes
from .app_settings import AppSettings
from .jsonify import ArrayStore, to_jsonable
from .worker_pump import WorkerPump

EXTENSIONS = ('results_api', 'forms_schema', 'scene_api', 'mesh_api', 'plot_export', 'settings_api',
              'model_view', 'flow_api', 'run_api', 'windows_api')
STATIC_DIR = Path(__file__).resolve().parent / 'static'
KEEPALIVE_SECONDS = 15.0
CLIENT_QUEUE_SIZE = 4000                    # SSE messages a slow client may lag behind before it is dropped
JOB_LOG_MAX_LINES = 100_000                 # as gui.main_window._JOB_LOG_MAX_LINES (View in browser / run log)
_JOB_LOG_EVENTS = {'log': 'level', 'error': None}   # broadcast types recorded in app.job_log (None: level 'error')
MAX_BODY_BYTES = 64 * 1024 ** 2
# user errors: a message for the user, no traceback (gui.helpers.USER_ERRORS + the file errors of open / save)
USER_ERRORS = (ValueError, KeyError, FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError,
               FileExistsError)
_LOOPBACK_NAMES = frozenset({'127.0.0.1', 'localhost', '::1', '[::1]'})
_CONTENT_TYPES = {'.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
                  '.css': 'text/css; charset=utf-8', '.html': 'text/html; charset=utf-8',
                  '.json': 'application/json', '.svg': 'image/svg+xml'}


class WorkerCallError(RuntimeError):
    """A worker_call fn raised (or found no session); message and the worker's traceback."""

    def __init__(self, message, worker_traceback=''):
        super().__init__(message)
        self.worker_traceback = worker_traceback


@dataclass
class Request:
    method: str
    path: str
    query: dict
    json: object
    handler: object = field(repr=False)     # the BaseHTTPRequestHandler (built-in streaming routes only)


_RESPONDED = object()   # handler result: the response was written already (SSE)


class _OwnedRLock:
    """RLock that knows whether the calling thread holds it (worker_call refuses to block while it does)."""

    def __init__(self):
        self._lock = threading.RLock()
        self._owner = None
        self._depth = 0

    def acquire(self, blocking=True, timeout=-1):
        acquired = self._lock.acquire(blocking, timeout)
        if acquired:
            self._owner = threading.get_ident()
            self._depth += 1
        return acquired

    def release(self):
        self._depth -= 1
        if self._depth == 0:
            self._owner = None
        self._lock.release()

    def held_by_current_thread(self) -> bool:
        return self._owner == threading.get_ident()

    __enter__ = acquire

    def __exit__(self, *exc_info):
        self.release()


class _Client:
    def __init__(self):
        self.queue = queue.Queue(CLIENT_QUEUE_SIZE)


class EventHub:
    """SSE fan-out: publish converts once (jsonify) and queues the encoded message on every client; never blocks."""

    def __init__(self, arrays):
        self._arrays = arrays
        self._clients = set()
        self._lock = threading.Lock()

    def subscribe(self):
        client = _Client()
        with self._lock:
            self._clients.add(client)
        return client

    def unsubscribe(self, client):
        with self._lock:
            self._clients.discard(client)

    def publish(self, event_type, payload):
        data = json.dumps(to_jsonable(payload, self._arrays), allow_nan=False, separators=(',', ':'))
        message = f'event: {event_type}\ndata: {data}\n\n'.encode()
        with self._lock:
            clients = list(self._clients)
        for client in clients:
            try:
                client.queue.put_nowait(message)
            except queue.Full:   # a stalled client: drop it (EventSource reconnects and re-reads /api/state)
                sys.stderr.write(f'open_sol.web: SSE client {CLIENT_QUEUE_SIZE} messages behind, disconnected\n')
                self._drop(client)

    def close(self):
        with self._lock:
            clients = list(self._clients)
        for client in clients:
            self._drop(client)

    def _drop(self, client):
        self.unsubscribe(client)
        while True:
            try:
                client.queue.get_nowait()
            except queue.Empty:
                break
        client.queue.put_nowait(None)


class WebApp:
    """The process's document, worker pump, SSE hub, array store and routes (contract: module docstring)."""

    def __init__(self, model_path=None, registry=None, extensions=EXTENSIONS):
        self.registry = registry if registry is not None else get_registry()
        self.doc_lock = _OwnedRLock()
        self.arrays = ArrayStore()
        self.hub = EventHub(self.arrays)
        self.static_scripts = []
        self.startup_errors = []
        self.startup_notices = []         # status-bar texts of the start (web.app: an opened window copy)
        self._routes = []                 # (method, prefix, handler, exact)
        self._event_hooks = {}            # event type -> [fn(data)] (on_event)
        self._hook_queue = queue.Queue()  # (fn, event_type, data, job) for the hook thread; None stops it
        threading.Thread(target=self._hook_loop, name='open_sol-web-hooks', daemon=True).start()
        self._describe_cache = {}
        self._describe_lock = threading.Lock()
        # (clock 'HH:MM:SS', level, message) of the messages since the last build / compute start (MainWindow._job_log)
        self.job_log = collections.deque(maxlen=JOB_LOG_MAX_LINES)
        self.document_generation = 0      # bumped on every document replace (new / open); compare, never `is document`
        self.build_issues = (None, [])    # (revision, [Issue]) of the last build: run_api sets it
        with self.doc_lock:
            self.document = ModelDocument(self.registry, make_template(DEFAULT_TEMPLATE, self.registry))
            if model_path:
                try:
                    self.document.open(model_path)
                except (OSError, ValueError, KeyError) as exc:
                    message = (f'Could not open {model_path}: {error_message(exc)}; showing the {DEFAULT_TEMPLATE} '
                               'template.')
                    self.startup_errors.append(message)
                    sys.stderr.write(message + '\n')
            self.pump = WorkerPump(self.doc_lock, self.broadcast, self.arrays, on_memory=self._on_memory,
                                   report=self.report_error)
            self._connect_document()
        self.bridge_state = self.pump
        self.app_settings = AppSettings()    # before the extensions: settings_api reuses it
        self._register_builtin_routes()
        for name in extensions:
            importlib.import_module(f'{__package__}.{name}').register(self)

    # ---- extension contract ----
    def route(self, method, path_prefix, handler, exact=False):
        if not path_prefix.startswith('/'):
            raise ValueError(f'route prefix must start with /: {path_prefix!r}')
        self._routes.append((method.upper(), path_prefix, handler, exact))

    def broadcast(self, event_type, data):
        if event_type in _JOB_LOG_EVENTS:
            level_key = _JOB_LOG_EVENTS[event_type]
            level = str(data.get(level_key, 'info')) if level_key else 'error'
            with self.doc_lock:   # readers copy it under the lock (a deque copied while appended to raises)
                self.job_log.append((time.strftime('%H:%M:%S'), level, str(data.get('message', '')).rstrip()))
        self.hub.publish(event_type, data)
        hooks = self._event_hooks.get(event_type)
        if hooks:
            with self.doc_lock:   # re-entrant: the pump publishes under it
                job = self.pump.run_state()['job']
            for fn in hooks:
                self._hook_queue.put((fn, event_type, data, job))

    def on_event(self, event_type, fn):
        self._event_hooks.setdefault(event_type, []).append(fn)

    def _hook_loop(self):
        while True:
            entry = self._hook_queue.get()
            if entry is None:
                return
            fn, event_type, data, job = entry
            try:
                fn(data, job)
            except Exception as exc:
                self.report_error(f'{event_type} hook {getattr(fn, "__qualname__", fn)!r} failed: {exc}',
                                  traceback.format_exc())

    def store_array(self, array) -> str:
        return self.arrays.put(array)['$array']

    def worker_call(self, fn, *args, timeout=None, needs_session=True):
        """fn(session, *args) (needs_session False: fn(*args)) on the worker; blocks for its result."""
        if self.doc_lock.held_by_current_thread():
            raise RuntimeError('worker_call while holding doc_lock would deadlock: release it first')
        done = threading.Event()
        outcome = {}

        def on_result(value):
            outcome['value'] = value
            done.set()

        def on_error(failed):
            outcome['error'] = failed
            done.set()
        with self.doc_lock:
            if needs_session:
                self.pump.call(lambda session: fn(session, *args), on_result, on_error, keep_if_replaced=True)
            else:
                self.pump.call_without_session(lambda: fn(*args), on_result, on_error, keep_if_replaced=True)
        if not done.wait(timeout):
            raise TimeoutError(f'worker call {getattr(fn, "__name__", fn)!r} did not finish within {timeout} s')
        if 'error' in outcome:
            raise WorkerCallError(outcome['error'].message, outcome['error'].traceback or '')
        return outcome['value']

    def report_error(self, message, details=''):
        """Unexpected failure: stderr and an `error` event (never swallowed)."""
        sys.stderr.write(f'open_sol.web error: {message}\n{details}\n')
        try:
            self.broadcast('error', {'message': str(message), 'traceback': str(details)})
        except Exception:
            traceback.print_exc()

    def shutdown(self):
        self.hub.close()
        self._hook_queue.put(None)
        self.pump.shutdown()

    # ---- document signals -> SSE ----
    def _connect_document(self):
        document = self.document
        document.changed.connect(lambda section, origin: self._publish_document(section))
        document.node_selected.connect(lambda path: self._publish_document('selection'))
        document.geometry_group_changed.connect(lambda names: self._publish_document('selection'))
        document.replaced.connect(self._on_replaced)
        document.dirty_changed.connect(lambda flag: self._publish_dirty())
        document.path_changed.connect(lambda path: self._publish_dirty())
        document.undo_state_changed.connect(self._publish_undo_state)
        document.notice.connect(lambda text: self.broadcast('notice', {'text': text}))
        document.issues_invalidated.connect(lambda: self.broadcast('issues', {}))

    def _on_replaced(self):
        """New / open (under doc_lock): jobs of the old model go out with current = False, extensions see a new
        document_generation."""
        self.document_generation += 1
        self.pump.advance_generation()

    def _publish_document(self, section):
        self.broadcast('document', {'section': section, 'version': self.document.revision,
                                    'selected': list(self.document.current_node)})

    def _publish_dirty(self):
        self.broadcast('dirty', {'dirty': self.document.dirty, 'path': self.document.path or ''})

    def _publish_undo_state(self):
        document = self.document
        self.broadcast('undo_state', {'can_undo': document.can_undo(), 'can_redo': document.can_redo(),
                                      'undo_text': document.undo_text(), 'redo_text': document.redo_text()})

    def _on_memory(self, status):
        self.document.set_memory_budget(status.budget, status.host_available)

    # ---- built-in routes ----
    def _register_builtin_routes(self):
        self.route('GET', '/', lambda app, req: self._static_file('index.html'), exact=True)
        self.route('GET', '/static', lambda app, req: self._static_file(req.path[len('/static/'):]))
        self.route('GET', '/events', lambda app, req: self._serve_events(req.handler))
        self.route('GET', '/api/state', lambda app, req: self.state())
        self.route('GET', '/api/describe', lambda app, req: self.describe(req.query.get('topic')))
        self.route('POST', '/api/command', lambda app, req: self.command(req.json))
        self.route('GET', '/api/files', lambda app, req: self.list_files(req.query.get('dir')))
        self.route('GET', '/array', lambda app, req: self._array(req.path[len('/array/'):]))

    def find_route(self, method, path):
        best = None
        for route_method, prefix, handler, exact in self._routes:
            if route_method != method:
                continue
            matches = path == prefix if exact else (path == prefix
                                                    or path.startswith(prefix.rstrip('/') + '/'))
            if matches and (best is None or len(prefix) > len(best[0])):
                best = (prefix, handler)
        return None if best is None else best[1]

    def state(self) -> dict:
        with self.doc_lock:
            document, pump = self.document, self.pump
            results_available = pump.results_spec is not None
            tree, node_paths = model_view.tree(document, self.registry, results_available)
            run = pump.run_state()
            run['results_current'] = document.results_current(pump.results_spec)
            return to_jsonable({
                'spec': document.spec_dict(),
                'tree': tree,
                'selected': list(document.current_node),
                'node': model_view.node_dict(document.spec_dict(), document.current_node),
                'geometry_group': list(document.geometry_group),
                'issues': model_view.issues_json(self._issues(), node_paths),
                'can_undo': document.can_undo(), 'can_redo': document.can_redo(),
                'undo_text': document.undo_text(), 'redo_text': document.redo_text(),
                'dirty': document.dirty, 'path': document.path or '', 'version': document.revision,
                'run': run, 'device': pump.device, 'memory': pump.last_memory_status,
                'startup_errors': list(self.startup_errors), 'startup_notices': list(self.startup_notices),
            }, self.arrays)

    def _issues(self) -> list:
        """The document's issues plus the last build's while the document is at its revision, errors first
        (MainWindow._refresh_validation); under doc_lock."""
        issues = list(self.document.issues())
        revision, build_issues = self.build_issues
        if revision is not None and revision == self.document.revision:
            def key(issue):
                return issue.level, tuple(issue.path), issue.message
            known = {key(issue) for issue in issues}
            issues.extend(issue for issue in build_issues if key(issue) not in known)
        issues.sort(key=lambda issue: ISSUE_LEVELS.index(issue.level))
        return issues

    def describe(self, topic=None):
        from ..model.describe import describe   # heavy module: loaded on first use
        with self._describe_lock:
            if topic not in self._describe_cache:
                self._describe_cache[topic] = to_jsonable(describe(topic, as_dict=True, registry=self.registry),
                                                          self.arrays)
            return self._describe_cache[topic]

    def list_files(self, directory=None) -> dict:
        if not directory:
            with self.doc_lock:
                path = self.document.path
            directory = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
        directory = os.path.abspath(os.path.expanduser(directory))
        entries = []
        with os.scandir(directory) as scan:
            for entry in scan:
                if entry.name.startswith('.'):
                    continue
                try:
                    is_dir = entry.is_dir()
                    stat = entry.stat()
                except OSError:
                    continue                   # broken link / vanished
                entries.append({'name': entry.name, 'is_dir': is_dir, 'size': None if is_dir else stat.st_size,
                                'size_text': '' if is_dir else format_bytes(stat.st_size), 'mtime': stat.st_mtime})
        entries.sort(key=lambda item: (not item['is_dir'], item['name'].casefold()))
        parent = os.path.dirname(directory)
        return {'dir': directory, 'parent': parent if parent != directory else None, 'entries': entries}

    def _static_file(self, name):
        root = STATIC_DIR.resolve()
        path = (root / unquote(name)).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise FileNotFoundError(f'no static file {name!r}')
        content_type = _CONTENT_TYPES.get(path.suffix) or mimetypes.guess_type(path.name)[0] or \
            'application/octet-stream'
        return content_type, path.read_bytes(), {'Cache-Control': 'no-cache'}

    def _array(self, array_id):
        array = self.arrays.get(array_id)
        if array is None:
            raise FileNotFoundError(f'array {array_id!r} is not (or no longer) stored')
        # reshape(-1).view(uint8), not memoryview.cast: cast refuses zero-size arrays (an empty ring / segment set)
        return ('application/octet-stream', memoryview(array.reshape(-1).view('u1')),
                {'X-Array-Shape': ','.join(map(str, array.shape)), 'X-Array-Dtype': array.dtype.name,
                 'Cache-Control': 'no-store'})

    def _serve_events(self, handler):
        client = self.hub.subscribe()
        try:
            handler.send_response(HTTPStatus.OK)
            handler.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            handler.send_header('Cache-Control', 'no-cache')
            handler.send_header('X-Accel-Buffering', 'no')
            handler.end_headers()
            handler.wfile.write(b'retry: 2000\n\n')
            handler.wfile.flush()
            while True:
                try:
                    message = client.queue.get(timeout=KEEPALIVE_SECONDS)
                except queue.Empty:
                    message = b': keep-alive\n\n'
                if message is None:
                    break
                handler.wfile.write(message)
                handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass                               # the page closed or reloaded
        finally:
            self.hub.unsubscribe(client)
            handler.close_connection = True
        return _RESPONDED

    # ---- commands ----
    def command(self, body):
        """POST /api/command: user errors -> {ok: false, error} (200); other exceptions propagate (500 + error event)."""
        if not isinstance(body, dict) or not isinstance(body.get('op'), str):
            return {'ok': False, 'error': 'expected a JSON object {"op": ..., "args": {...}}'}
        op, args = body['op'], body.get('args') or {}
        method = COMMANDS.get(op)
        if method is None:
            return {'ok': False, 'error': f'unknown op {op!r}; valid: {", ".join(COMMANDS)}'}
        if not isinstance(args, dict):
            return {'ok': False, 'error': f'{op}: args must be a JSON object'}
        try:
            _bind(method, self, args, op)
            result = method(self, **args)
        except USER_ERRORS as exc:
            return {'ok': False, 'error': error_message(exc)}
        return {'ok': True, 'result': to_jsonable(result, self.arrays)}

    def _cmd_select(self, path):
        with self.doc_lock:
            self.document.select(_node_path(path))
            return list(self.document.current_node)

    def _cmd_select_geometry(self, names, current):
        with self.doc_lock:
            self.document.select_geometry(names, current)

    def _cmd_toggle_geometry_group(self, name):
        with self.doc_lock:
            self.document.toggle_geometry_group(name)

    def _cmd_select_geometry_range(self, name, anchor=None, add=False):
        """Tree Shift+click (app_state.tree.select_geometry_range); returns the anchor of the next range."""
        with self.doc_lock:
            return select_geometry_range(self.document, str(name), anchor, bool(add))

    def _cmd_set(self, path, key, value):
        with self.doc_lock:
            return model_view.set_value(self.document, path, key, value)

    def _cmd_add(self, what, **kwargs):
        """add {what: parameter | geometry | combine_geometry | selection | material | physics | feature | coupling |
        solver | mesh | derived_value | analytic_curve | derived_curve, ...the ModelDocument adder's arguments}."""
        method_name = _ADDERS.get(what)
        if method_name is None:
            raise ValueError(f'cannot add {what!r}; valid: {", ".join(_ADDERS)}')
        with self.doc_lock:
            method = getattr(self.document, method_name)
            _bind(method, None, kwargs, f'add {what}')
            return method(**kwargs)

    def _cmd_delete(self, path=None, names=None):
        with self.doc_lock:
            if names is not None:
                self.document.delete_geometry(names)
            elif path is not None:
                self.document.delete_node(_node_path(path))
            else:
                raise ValueError('delete needs path or names (geometry objects)')

    def _cmd_delete_current(self):
        """Edit > Delete node / the Delete key in the tree or canvas (app_state.tree.delete_current)."""
        with self.doc_lock:
            delete_current(self.document)

    def _cmd_rename(self, path, name):
        with self.doc_lock:
            self.document.rename_node(_node_path(path), name)

    def _cmd_duplicate(self, path):
        with self.doc_lock:
            return self.document.duplicate_node(_node_path(path))

    def _cmd_move(self, path, delta):
        with self.doc_lock:
            self.document.move_node(_node_path(path), int(delta))

    def _cmd_enable(self, path, enabled):
        with self.doc_lock:
            self.document.set_enabled(_node_path(path), bool(enabled))

    def _cmd_undo(self):
        with self.doc_lock:
            self.document.undo()

    def _cmd_redo(self):
        with self.doc_lock:
            self.document.redo()

    def _cmd_new(self, template=None):
        with self.doc_lock:
            self.document.new_model(template)

    def _cmd_open(self, file):
        """Open a model file; a missing one leaves the recent files (gui.main_window._open_path). Returns the status
        text."""
        file = os.path.abspath(os.path.expanduser(file))
        try:
            with self.doc_lock:
                self.document.open(file)
                path = self.document.path
        except FileNotFoundError:
            self.app_settings.remove_recent_file(file)
            raise
        self._remember_model_file(path)
        return f'Opened {path}'

    def _cmd_open_example(self, file):
        """Untitled copy of an examples/ model (`file`: an entry of GET /api/examples). Save asks for a name, never
        overwrites the example; as gui.main_window._open_example it is not a recent file (a recent entry opens it
        titled, so Save would overwrite the example)."""
        path = model_view.example_path(file)
        with self.doc_lock:
            self.document.new_from_file(path)
        return f'Opened example {path} as an untitled model (Save As keeps your changes)'

    def _cmd_save(self, file=None):
        """Save (file: Save As); returns the status text (gui.main_window._save_to)."""
        with self.doc_lock:
            self.document.save(os.path.expanduser(file) if file else None)
            path = self.document.path
        self._remember_model_file(path)
        return f'Saved {path} (results are not saved with the model: File > Save run)'

    def _remember_model_file(self, path):
        """Recent files and the model folder after Open / Save (gui.main_window); outside doc_lock (file lock)."""
        self.app_settings.add_recent_file(path)
        self.app_settings.remember_directory(path, 'model')

    def _cmd_build(self):
        with self.doc_lock:
            self.job_log.clear()          # MainWindow._start_job: the log of this job only
            self.pump.build(self.document.spec)

    def _cmd_compute(self):
        """Validate first (errors: refused), then run the study with the GUI-only run features (main_window._compute)."""
        with self.doc_lock:
            errors = [issue for issue in self.document.issues() if issue.level == 'error']
            if errors:
                raise ValueError(f'{len(errors)} validation error{"s" if len(errors) != 1 else ""}: fix them before '
                                 'computing')
            self.job_log.clear()
            self.pump.run(with_gui_run_features(self.document.spec, self.registry))

    def _cmd_stop(self):
        with self.doc_lock:
            self.pump.stop()

    def _cmd_pause(self):
        with self.doc_lock:
            self.pump.pause()

    def _cmd_resume(self):
        with self.doc_lock:
            self.pump.resume()

    def _cmd_set_live_field(self, physics, component, max_pixels=250_000):
        with self.doc_lock:
            self.pump.set_live_field(physics, component, int(max_pixels))

    def _cmd_list_templates(self):
        return model_view.templates(self.registry)

    def _cmd_list_examples(self, folder=None):
        """The GET /api/examples tree (settings_api's route, its one ExampleCatalog), for the front end's op."""
        handler = self.find_route('GET', '/api/examples')
        if handler is None:
            raise RuntimeError('no GET /api/examples route: the settings_api extension is not registered')
        return handler(self, Request('GET', '/api/examples', {} if folder is None else {'folder': str(folder)},
                                     None, None))


COMMANDS = {
    'select': WebApp._cmd_select, 'select_geometry': WebApp._cmd_select_geometry,
    'toggle_geometry_group': WebApp._cmd_toggle_geometry_group,
    'select_geometry_range': WebApp._cmd_select_geometry_range, 'set': WebApp._cmd_set, 'add': WebApp._cmd_add,
    'delete': WebApp._cmd_delete, 'delete_current': WebApp._cmd_delete_current, 'rename': WebApp._cmd_rename, 'duplicate': WebApp._cmd_duplicate,
    'move': WebApp._cmd_move, 'enable': WebApp._cmd_enable, 'undo': WebApp._cmd_undo, 'redo': WebApp._cmd_redo,
    'new': WebApp._cmd_new, 'open': WebApp._cmd_open, 'open_example': WebApp._cmd_open_example,
    'save': WebApp._cmd_save, 'build': WebApp._cmd_build, 'compute': WebApp._cmd_compute, 'stop': WebApp._cmd_stop,
    'pause': WebApp._cmd_pause, 'resume': WebApp._cmd_resume, 'set_live_field': WebApp._cmd_set_live_field,
    'list_templates': WebApp._cmd_list_templates, 'list_examples': WebApp._cmd_list_examples,
}
# add {what} -> ModelDocument method (its keyword arguments come from the command args)
_ADDERS = {'parameter': 'add_parameter', 'geometry': 'add_geometry', 'combine_geometry': 'combine_geometry',
           'selection': 'add_selection', 'material': 'add_material', 'physics': 'add_physics',
           'feature': 'add_feature', 'coupling': 'add_coupling', 'solver': 'add_solver', 'mesh': 'add_mesh',
           'derived_value': 'add_derived_value', 'analytic_curve': 'add_analytic_curve',
           'derived_curve': 'add_derived_curve'}


def _node_path(path) -> tuple:
    """Node path tuple of a JSON list of strings; ValueError otherwise."""
    if not isinstance(path, list) or not path or not all(isinstance(part, str) for part in path):
        raise ValueError(f'a node path is a non-empty list of strings, got {path!r}')
    return tuple(path)


def _bind(function, owner, kwargs, what):
    """ValueError (a user error) naming the accepted arguments when kwargs do not fit function."""
    try:
        if owner is None:
            inspect.signature(function).bind(**kwargs)
        else:
            inspect.signature(function).bind(owner, **kwargs)
    except TypeError as exc:
        names = [name for name in inspect.signature(function).parameters if name != 'self']
        raise ValueError(f'{what}: {exc}; arguments: {", ".join(names) or "none"}') from None


# ---- HTTP ----
class _Handler(BaseHTTPRequestHandler):
    server_version = 'open_sol-web'
    protocol_version = 'HTTP/1.1'

    def do_GET(self):
        self._handle('GET')

    def do_POST(self):
        self._handle('POST')

    def log_message(self, format, *args):   # noqa: A002  (no access log; errors go through report_error)
        pass

    def _handle(self, method):
        app = self.server.app
        url = urlsplit(self.path)
        try:
            if not self._origin_allowed(method):
                self._send_json(HTTPStatus.FORBIDDEN, {'ok': False, 'error': 'request from another origin refused'})
                return
            handler = app.find_route(method, url.path)
            if handler is None:
                self._send_json(HTTPStatus.NOT_FOUND, {'ok': False, 'error': f'no route {method} {url.path}'})
                return
            body = self._read_json() if method == 'POST' else None
            query = {key: values[0] for key, values in parse_qs(url.query).items()}
            result = handler(app, Request(method, url.path, query, body, self))
        except USER_ERRORS as exc:
            status = HTTPStatus.NOT_FOUND if isinstance(exc, FileNotFoundError) else HTTPStatus.BAD_REQUEST
            self._send_json(status, {'ok': False, 'error': error_message(exc)})
            return
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            app.report_error(f'{method} {url.path}: {type(exc).__name__}: {exc}', traceback.format_exc())
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                            {'ok': False, 'error': f'internal error: {type(exc).__name__}: {exc}'})
            return
        if result is _RESPONDED:
            return
        if isinstance(result, tuple):
            content_type, data, *extra = result
            self._send(HTTPStatus.OK, content_type, data, extra[0] if extra else {})
        else:
            self._send_json(HTTPStatus.OK, result)

    def _origin_allowed(self, method) -> bool:
        """DNS-rebinding / cross-site guard on a loopback server: the Host must be a loopback name; a POST must be
        JSON (a cross-site form cannot send that without a preflight we never answer) from no or our own origin."""
        if not self.server.loopback_only:
            return True
        if urlsplit(f"//{self.headers.get('Host') or ''}").hostname not in _LOOPBACK_NAMES:
            return False
        if method == 'POST':
            if not (self.headers.get('Content-Type') or '').startswith('application/json'):
                return False
            origin = self.headers.get('Origin')
            if origin and urlsplit(origin).hostname not in _LOOPBACK_NAMES:
                return False
        return True

    def _read_json(self):
        length = int(self.headers.get('Content-Length') or 0)
        if length > MAX_BODY_BYTES:
            raise ValueError(f'request body of {length} bytes is too large')
        raw = self.rfile.read(length) if length else b''
        if not raw:
            return None
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise ValueError(f'request body is not JSON: {exc}') from None

    def _send_json(self, status, payload):
        data = json.dumps(payload, allow_nan=False, separators=(',', ':')).encode()
        self._send(status, 'application/json; charset=utf-8', data, {'Cache-Control': 'no-store'})

    def _send(self, status, content_type, data, headers):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data) if isinstance(data, bytes) else data.nbytes))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)


class WebServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, app, host, port):
        if ':' in host:
            self.address_family = socket.AF_INET6
        super().__init__((host, port), _Handler)
        self.app = app
        self.loopback_only = host in _LOOPBACK_NAMES

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        shown = 'localhost' if host in ('0.0.0.0', '::') else (f'[{host}]' if ':' in host else host)
        return f'http://{shown}:{port}/'
