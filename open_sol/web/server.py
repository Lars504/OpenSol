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
                         First on every connection: job_log {lines: [[clock, level, message]]}, the last
                         JOB_LOG_REPLAY_LINES of app.job_log (a reloaded page shows the running job's messages), never
                         again in a later log event of that connection.
                         Extensions add: mesh_store {mesh} (mesh_api), scene_field {key} (scene_api), run_status /
                         status / alert (run_api), shutdown (windows_api), circuit {revision} (circuit_api: read
                         GET /api/circuit again).
                         Iteration log (worker_pump, read through iterations_api's GET /api/iterations): iterations
                         {run, version, current}, the worker's per-iteration solver values changed (at most every
                         WorkerJobs ITERATIONS_PERIOD_S while a job records; the last change at once when the worker
                         idles); run changes with every build / run job.
  GET  /api/state        {spec, tree (model_view.tree nodes), selected, geometry_group, issues,
                         can_undo, can_redo, undo_text, redo_text, dirty, path, version, run: {built, running, paused, job, results_current}, device, memory,
                         startup_errors, startup_notices, instance (random per server process: a page that
                         reconnects to another process, e.g. a restarted server on the same port, reloads itself)}
  POST /api/command      {op, args} -> {ok: true, result} | {ok: false, error} (ops: COMMANDS below)
  GET  /api/files?dir=   {dir, parent, entries: [{name, is_dir, size, size_text, mtime}]} (hidden names skipped)
  GET  /array/<id>       raw little-endian C-order bytes (headers X-Array-Shape, X-Array-Dtype)
Arrays inside any JSON payload are {'$array': id, 'shape', 'dtype'} references (jsonify.ArrayStore), never lists.
Each extension's routes are listed in its module docstring; Compare runs (saved run folders and This run side by
side, `/?view=compare` alone in a tab): compare_api, GET /api/compare and POST /api/compare/{runs, overview, view,
export_curves, field}; Performance (the run history, `/?view=performance` alone in a tab): performance_api, GET
/api/performance and /api/performance/picture.svg, POST /api/performance/save; the canvas field's animation and movie export: animation_api, GET /api/animation/{choices,
frame_image}, POST /api/animation and /api/animation/movie, GET /static/video.js (page_common.js's recorder as
window.OSVideo; an exact route, so it wins over the '/static' prefix); File > Export layout… / Import layout…
(fabrication files of the geometry, and geometry from them): layout_api, GET /api/layout/info, POST
/api/layout/export, GET /api/layout/import_info, POST /api/layout/import_layers and /api/layout/import; photonic
circuits (a second kind of document beside the model, `/?view=circuit` alone in a tab): circuit_api, /api/circuit/*.

Extension contract (modules open_sol.web.<name> for name in EXTENSIONS, each imported at start-up and given
`register(app)`; any failure, a missing module included, stops the start):
  app.route(method, path_prefix, handler): the longest matching prefix wins, over the built-in routes too;
      handler(app, req) with req.path, req.query (dict str -> str, first value), req.json (parsed body or None).
      Return a dict / list -> JSON 200, or a tuple (content_type, bytes); raising one of USER_ERRORS -> 400
      {ok: false, error} (a refusal: raise it with a `raise` statement; one the interpreter or a library raised, e.g.
      a missing dict key, also writes its traceback to stderr); any other exception, or a returned payload JSON cannot
      hold (NaN), -> 500 + an `error` SSE event.
  app.document (ModelDocument): every access under `with app.doc_lock:` (an RLock; document signal handlers run
      under it).
  app.worker_call(fn, *args, timeout=None): runs fn(session, *args) on the worker like WorkerBridge.call, blocks,
      returns its result or raises WorkerCallError (message + worker traceback); TimeoutError after timeout s.
      Never call it while holding doc_lock (RuntimeError: the pump needs the lock to deliver the result).
  app.broadcast(event_type, data_dict); app.store_array(ndarray) -> id (served at /array/<id>, LRU-bounded); a `log`
      broadcast outside the hook thread is published from it (in order with the lines hooks log for earlier events).
  app.bridge_state: results_spec, last_build_summary, last_study_summary (WorkerBridge's meaning and clearing rules):
      the raw worker state, also a replaced model's session. Views read app.results_bridge() instead (results_api's
      _bridge_snapshot: {results_spec, last_build_summary, last_study_summary, busy}, None-s while the session is a
      replaced model's; callable under doc_lock).
  app.build_issues: (revision, [Issue]) of the last build (run_api): /api/state lists them with the document's issues
      while document.revision == revision (MainWindow._refresh_validation).
  app.job_request: (document revision, document path) at the last build / compute request (set under doc_lock with
      the submit; run_api's build issues and Save run model file).
  app.document_generation: int bumped (under doc_lock) on every document replace (new / open; the ModelDocument
      object itself stays; a random start per process): read it under doc_lock before and after a worker_call to drop stale results.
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
import contextlib
import importlib
import inspect
import ipaddress
import json
import linecache
import math
import mimetypes
import os
import queue
import secrets
import socket
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

from ..app_state.defaults import DEFAULT_TEMPLATE, USER_ERRORS as EDIT_ERRORS
from ..app_state.canvas_model import NODE_VIEWS
from ..app_state.document import ModelDocument
from ..app_state.examples import is_example_file
from ..app_state.tree import select_geometry_range
from ..core.run_times import checked_level
from ..model.expressions import error_message
from ..model.schema import ISSUE_LEVELS, get_registry, with_gui_run_features
from ..model.templates import make_template
from . import model_view
from ..core.gpu_memory import format_bytes
from .app_settings import AppSettings
from .jsonify import ArrayStore, to_jsonable
from .worker_pump import WorkerPump

EXTENSIONS = ('results_api', 'forms_schema', 'scene_api', 'animation_api', 'mesh_api', 'plot_export',
              'settings_api', 'model_view', 'flow_api', 'run_api', 'windows_api', 'iterations_api',
              'compare_api', 'method_compare_api', 'performance_api', 'layout_api', 'circuit_api')
STATIC_DIR = Path(__file__).resolve().parent / 'static'
KEEPALIVE_SECONDS = 15.0
SSE_WRITE_TIMEOUT_SECONDS = 60.0            # an SSE client not reading for this long is dropped
IDLE_CONNECTION_SECONDS = 300.0             # keep-alive connections without a request for this long are closed
CLIENT_QUEUE_SIZE = 4000                    # SSE messages a slow client may lag behind before it is dropped
JOB_LOG_MAX_LINES = 100_000                 # as gui.main_window._JOB_LOG_MAX_LINES (View in browser / run log)
JOB_LOG_REPLAY_LINES = 5000                 # job_log lines sent to a connecting page (its Messages view keeps 5000)
_JOB_LOG_EVENTS = {'log': 'level', 'error': None}   # broadcast types recorded in app.job_log (None: level 'error')
# broadcast types published from the hook thread when broadcast elsewhere: a hook's own log lines (RunFollower's sweep /
# build / study lines) then stay in worker event order with the worker's log events, as the Qt Messages view shows them
_HOOK_ORDERED_EVENTS = frozenset({'log'})
MAX_BODY_BYTES = 64 * 1024 ** 2
# user errors of a request: a message for the user, no traceback (app_state.defaults.USER_ERRORS + the file errors of
# the file routes); one not raised by a `raise` statement of open_sol code also writes its traceback to stderr
# (_log_implicit_refusal)
USER_ERRORS = EDIT_ERRORS + (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError, FileExistsError)
_PACKAGE_PREFIX = str(Path(__file__).resolve().parents[1]) + os.sep   # the open_sol package folder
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

    def encode(self, event_type, payload) -> bytes:
        data = json.dumps(to_jsonable(payload, self._arrays), allow_nan=False, separators=(',', ':'))
        return f'event: {event_type}\ndata: {data}\n\n'.encode()

    def publish(self, event_type, payload):
        message = self.encode(event_type, payload)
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
        self._hook_queue = queue.Queue()  # (fn | None: publish, event_type, data, job) for the hook thread; None stops it
        self._hook_thread = threading.Thread(target=self._hook_loop, name='open_sol-web-hooks', daemon=True)
        self._hook_thread.start()
        # (clock 'HH:MM:SS', level, message) of the messages since the last build / compute start (MainWindow._job_log)
        self.job_log = collections.deque(maxlen=JOB_LOG_MAX_LINES)
        # bumped on every document replace (new / open); compare, never `is document`. Starts at a random value: a
        # page reconnecting to a restarted server sees a new generation (its view choices belong to the old model)
        self.document_generation = secrets.randbelow(2 ** 31)
        self.instance = secrets.token_hex(8)   # /api/state `instance`: a page reconnecting to another process reloads
        self.build_issues = (None, [])    # (revision, [Issue]) of the last build: run_api sets it
        # (document revision, document path) at the last build / compute request, set under doc_lock with the submit
        # (MainWindow._requested_revision / _job_model_file): run_api's build issues and Save run model file
        self.job_request = (None, None)
        with self.doc_lock:
            self.document = ModelDocument(self.registry, make_template(DEFAULT_TEMPLATE, self.registry))
            if model_path:
                try:
                    self.document.open(model_path)
                except (OSError, ValueError, KeyError) as exc:
                    message = (f'Could not open {model_path}: {error_message(exc)}\n'   # gui.app's text
                               f'Showing the {DEFAULT_TEMPLATE} template.')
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
        if event_type in _HOOK_ORDERED_EVENTS and threading.current_thread() is not self._hook_thread:
            self._hook_queue.put((None, event_type, data, None))   # after the hooks of the events before it
            return
        self._publish(event_type, data)

    def _publish(self, event_type, data):
        if event_type in _JOB_LOG_EVENTS:
            level_key = _JOB_LOG_EVENTS[event_type]
            level = str(data.get(level_key, 'info')) if level_key else 'error'
            # readers copy it under the lock (a deque copied while appended to raises); published under it too, so a
            # connecting page's job_log copy (_serve_events) and its later log events never hold a line twice
            with self.doc_lock:
                self.job_log.append((time.strftime('%H:%M:%S'), level, str(data.get('message', '')).rstrip()))
                self.hub.publish(event_type, data)
        else:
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
                if fn is None:
                    self._publish(event_type, data)
                else:
                    fn(data, job)
            except Exception as exc:
                self.report_error(f'{event_type} hook {getattr(fn, "__qualname__", fn)!r} failed: {exc}',
                                  traceback.format_exc())

    def results_bridge(self):
        """The bridge state every view reads (results_spec, last_build_summary, last_study_summary, busy): results_api
        replaces this default with its _bridge_snapshot (stale builds, closed studies); a session of a replaced model
        reads as none here too."""
        with self.doc_lock:
            pump = self.pump
            stale = pump.results_stale
            return SimpleNamespace(results_spec=None if stale else pump.results_spec,
                                   last_build_summary=None if stale else pump.last_build_summary,
                                   last_study_summary=None if stale else pump.last_study_summary,
                                   busy=bool(pump.busy))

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
            results_spec = self.results_bridge().results_spec   # None for a replaced model's session
            tree, node_paths = model_view.tree(document, self.registry, results_spec is not None)
            run = pump.run_state()
            run['results_current'] = document.results_current(results_spec)
            return to_jsonable({
                'spec': document.spec_dict(),
                'tree': tree,
                'selected': list(document.current_node),
                # canvas_model.NODE_VIEWS by a node path's first element: a tree click on one raises the Model panel
                'node_views': {node[0]: view for node, view in NODE_VIEWS.items()},
                'geometry_group': list(document.geometry_group),
                'issues': model_view.issues_json(self._issues(), node_paths),
                'can_undo': document.can_undo(), 'can_redo': document.can_redo(),
                'undo_text': document.undo_text(), 'redo_text': document.redo_text(),
                'dirty': document.dirty, 'path': document.path or '', 'version': document.revision,
                'run': run, 'device': pump.device, 'memory': pump.last_memory_status,
                'startup_errors': list(self.startup_errors), 'startup_notices': list(self.startup_notices),
                'instance': self.instance,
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
        with self.doc_lock:   # job_log lines are appended and published under it (_publish)
            client = self.hub.subscribe()
            lines = list(self.job_log)[-JOB_LOG_REPLAY_LINES:]
            client.queue.put_nowait(self.hub.encode('job_log', {'lines': [list(line) for line in lines]}))
        # a client that stops reading (suspended laptop, dead tunnel) must not pin this thread in a blocked write
        handler.connection.settimeout(SSE_WRITE_TIMEOUT_SECONDS)
        try:
            handler.send_response(HTTPStatus.OK)
            handler.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            handler.send_header('Cache-Control', 'no-cache')
            handler.send_header('X-Accel-Buffering', 'no')
            handler.send_header('X-Content-Type-Options', 'nosniff')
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
        except OSError as exc:
            if not _client_gone(exc):
                raise
            # the page closed or reloaded, or stopped reading (write timeout)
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
            _log_implicit_refusal(exc, f'command {op!r}')
            return {'ok': False, 'error': error_message(exc)}
        return {'ok': True, 'result': to_jsonable(result, self.arrays)}

    def _cmd_select(self, path):
        with self.doc_lock:
            self.document.select(_node_path(path))
            return list(self.document.current_node)

    def _cmd_toggle_geometry_group(self, name):
        name = _text(name, 'name')
        with self.doc_lock:
            self.document.toggle_geometry_group(name)

    def _cmd_select_geometry_range(self, name, anchor=None, add=False):
        """Tree Shift+click (app_state.tree.select_geometry_range); returns the anchor of the next range."""
        with self.doc_lock:
            return select_geometry_range(self.document, str(name), anchor, bool(add))

    def _cmd_add(self, what, **kwargs):
        """add {what: parameter | geometry | combine_geometry | selection | material | physics | feature | coupling |
        solver | mesh | derived_value | analytic_curve | derived_curve, ...the ModelDocument adder's arguments}."""
        method_name = _ADDERS.get(what) if isinstance(what, str) else None
        if method_name is None:
            raise ValueError(f'cannot add {what!r}; valid: {", ".join(_ADDERS)}')
        with self.doc_lock:
            method = getattr(self.document, method_name)
            _bind(method, None, kwargs, f'add {what}')
            return method(**kwargs)

    def _cmd_undo(self):
        with self.doc_lock:
            self.document.undo()

    def _cmd_redo(self):
        with self.doc_lock:
            self.document.redo()

    def _cmd_new(self, template=None):
        template = None if template is None else _text(template, 'template')
        with self.doc_lock:
            self.document.new_model(template)

    def _cmd_open(self, file):
        """Open a model file; a failure is refused with Qt's text, and a file that does not exist leaves the recent
        files (gui.main_window._open_path). Returns the status text."""
        file = os.path.abspath(os.path.expanduser(_text(file, 'file')))
        try:
            with self.doc_lock:
                self.document.open(file)
                path = self.document.path
        except (OSError, ValueError, KeyError) as exc:
            if not os.path.exists(file):
                self.app_settings.remove_recent_file(file)
            raise ValueError(f'Could not open {file}:\n{error_message(exc)}') from None
        self._remember_model_file(path)
        return f'Opened {path}'

    def _cmd_open_example(self, file):
        """Untitled copy of an examples/ model (`file`: an entry of GET /api/examples). Save asks for a name, never
        overwrites the example; recorded as a recent file, which Open recent reopens the same way (_cmd_open_recent,
        gui.main_window._open_example_copy)."""
        return self._open_example_copy(model_view.example_path(_text(file, 'file')))

    def _cmd_open_recent(self, file):
        """File > Open recent: an examples/ file (`app_state.examples.is_example_file`) as an untitled copy, any other
        model file as Open."""
        file = os.path.abspath(os.path.expanduser(_text(file, 'file')))
        return self._open_example_copy(Path(file)) if is_example_file(file) else self._cmd_open(file)

    def _open_example_copy(self, path):
        try:
            with self.doc_lock:
                self.document.new_from_file(path)
        except (OSError, ValueError, KeyError) as exc:
            if not os.path.exists(path):
                self.app_settings.remove_recent_file(path)
            raise ValueError(f'Could not open {path}:\n{error_message(exc)}') from None
        self.app_settings.add_recent_file(path)     # outside doc_lock (file lock); not the model folder
        return f'Opened example {path} as an untitled model (Save As keeps your changes)'

    def _cmd_save(self, file=None):
        """Save (file: Save As); returns the status text (gui.main_window._save_to)."""
        with self.doc_lock:
            target = os.path.abspath(os.path.expanduser(_text(file, 'file'))) if file else self.document.path
            if target is None:
                self.document.save()      # its ValueError: no file yet (the page asks for a name first)
            try:
                self.document.save(target)
            except (OSError, ValueError) as exc:
                raise ValueError(f'Could not save {target}:\n{error_message(exc)}') from None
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
            self.job_request = (self.document.revision, self.document.path)

    def _cmd_compute(self, timing='basic'):
        """Validate first (errors: refused), then run the study with the GUI-only run features (main_window._compute);
        timing: how closely the run is timed (core.run_times.LEVELS; the results are the same at each)."""
        timing = checked_level(timing)
        with self.doc_lock:
            errors = [issue for issue in self.document.issues() if issue.level == 'error']
            if errors:
                raise ValueError(f'{len(errors)} validation error{"s" if len(errors) != 1 else ""}: fix them before '
                                 'computing')
            self.job_log.clear()
            self.pump.run(with_gui_run_features(self.document.spec, self.registry), timing, self.document.run_origin())
            self.job_request = (self.document.revision, self.document.path)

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
        if not isinstance(max_pixels, (int, float)) or isinstance(max_pixels, bool) or max_pixels < 1:
            raise ValueError(f'max_pixels must be a number >= 1, got {max_pixels!r}')
        physics, component = _text(physics, 'physics'), _text(component, 'component')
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
    'select': WebApp._cmd_select, 'toggle_geometry_group': WebApp._cmd_toggle_geometry_group,
    'select_geometry_range': WebApp._cmd_select_geometry_range, 'add': WebApp._cmd_add, 'undo': WebApp._cmd_undo,
    'redo': WebApp._cmd_redo, 'new': WebApp._cmd_new, 'open': WebApp._cmd_open,
    'open_example': WebApp._cmd_open_example, 'open_recent': WebApp._cmd_open_recent, 'save': WebApp._cmd_save,
    'build': WebApp._cmd_build,
    'compute': WebApp._cmd_compute, 'stop': WebApp._cmd_stop, 'pause': WebApp._cmd_pause,
    'resume': WebApp._cmd_resume, 'set_live_field': WebApp._cmd_set_live_field,
    'list_templates': WebApp._cmd_list_templates, 'list_examples': WebApp._cmd_list_examples,
}
# add {what} -> ModelDocument method (its keyword arguments come from the command args)
_ADDERS = {'parameter': 'add_parameter', 'geometry': 'add_geometry', 'combine_geometry': 'combine_geometry',
           'selection': 'add_selection', 'material': 'add_material', 'physics': 'add_physics',
           'feature': 'add_feature', 'coupling': 'add_coupling', 'solver': 'add_solver', 'mesh': 'add_mesh',
           'derived_value': 'add_derived_value', 'analytic_curve': 'add_analytic_curve',
           'derived_curve': 'add_derived_curve'}


def _text(value, name) -> str:
    """A command's string argument; ValueError (a refusal) for another JSON type."""
    if not isinstance(value, str):
        raise ValueError(f'{name} must be a string, got {value!r}')
    return value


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
    timeout = IDLE_CONNECTION_SECONDS     # socket reads: an idle keep-alive connection frees its thread

    def do_GET(self):
        self._handle('GET')

    def do_POST(self):
        self._handle('POST')

    def log_message(self, format, *args):   # noqa: A002  (no access log; errors go through report_error)
        pass

    def _handle(self, method):
        app = self.server.app
        url = urlsplit(self.path)
        # a body left unread would be parsed as the next request of this connection (a refused cross-site form POST
        # could smuggle a JSON POST without Origin in its body): every reply before the body is read closes it
        self._body_unread = bool(self.headers.get('Content-Length') not in (None, '', '0')
                                 or self.headers.get('Transfer-Encoding'))
        try:
            refusal = self._refusal(method)
            if refusal:
                self._send_json(HTTPStatus.FORBIDDEN, {'ok': False, 'error': refusal})
                return
            handler = app.find_route(method, url.path)
            if handler is None:
                self._send_json(HTTPStatus.NOT_FOUND, {'ok': False, 'error': f'no route {method} {url.path}'})
                return
            body = self._read_json() if method == 'POST' else None
            # surrogateescape: a %XX byte of a non-UTF-8 file name stays that byte for os functions (app.js pathQuery)
            query = {key: values[0] for key, values in parse_qs(url.query, errors='surrogateescape').items()}
            result = handler(app, Request(method, url.path, query, body, self))
            if result is _RESPONDED:
                return
        except USER_ERRORS as exc:
            _log_implicit_refusal(exc, f'{method} {url.path}')
            status = HTTPStatus.NOT_FOUND if isinstance(exc, FileNotFoundError) else HTTPStatus.BAD_REQUEST
            self._send_json(status, {'ok': False, 'error': error_message(exc)})
            return
        except OSError as exc:
            if _client_gone(exc):
                self.close_connection = True
                return
            self._internal_error(app, method, url, exc)
            return
        except Exception as exc:
            self._internal_error(app, method, url, exc)
            return
        try:   # outside the refusals: a payload JSON cannot hold (NaN: ValueError, an unknown type) is a bug, a 500
            if isinstance(result, tuple):
                content_type, data, *extra = result
                reply = (content_type, data, extra[0] if extra else {})
            else:   # serialised before the status line: a failure here still answers (not a dead socket)
                reply = ('application/json; charset=utf-8', _json_bytes(result), {'Cache-Control': 'no-store'})
        except Exception as exc:
            self._internal_error(app, method, url, exc)
            return
        try:
            self._send(HTTPStatus.OK, *reply)
        except OSError as exc:
            if not _client_gone(exc):
                raise
            self.close_connection = True

    def _internal_error(self, app, method, url, exc):
        app.report_error(f'{method} {url.path}: {type(exc).__name__}: {exc}', traceback.format_exc())
        with contextlib.suppress(OSError):
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                            {'ok': False, 'error': f'internal error: {type(exc).__name__}: {exc}'})

    def _refusal(self, method) -> str:
        """DNS-rebinding / cross-site guard ('' = allowed), for every bind address: the Host must be a loopback name
        (another bind address: also an IP address or this machine's own name, see _host_refusal); a browser's
        cross-site or other-port request (Sec-Fetch-Site) is refused unless it is a navigation (a link or New window's
        tab: GETs change nothing); a POST must be JSON (a cross-site form cannot send that without a preflight we never
        answer) from no Origin or the Host's own."""
        host = self.headers.get('Host') or ''
        refused = self._host_refusal(host)
        if refused:
            return refused
        if self.headers.get('Sec-Fetch-Site') in ('cross-site', 'same-site') and not (
                method == 'GET' and self.headers.get('Sec-Fetch-Mode') == 'navigate'):
            return 'request from another site refused'
        if method == 'POST':
            if not (self.headers.get('Content-Type') or '').startswith('application/json'):
                return 'POST bodies must be application/json'
            origin = self.headers.get('Origin')
            if origin is not None and urlsplit(origin).netloc.lower() != host.lower():
                return f'request from origin {origin!r} refused'
        return ''

    def _host_refusal(self, host) -> str:
        """'' when the Host header may name this server. DNS rebinding points an attacker's DNS name at this address,
        so its pages are same-origin with it (Origin == Host, Sec-Fetch-Site same-origin): only the Host shows it.
        Loopback bind: loopback names only. Another bind address: also IP addresses (a rebinding needs a DNS name) and
        this machine's own name (socket.gethostname); any other DNS name is refused."""
        try:
            name = urlsplit(f'//{host}').hostname
        except ValueError:
            return f'request for host {host!r} refused (not a host name)'
        if name in _LOOPBACK_NAMES:
            return ''
        if self.server.loopback_only:
            return f'request for host {host!r} refused (loopback names only)'
        if name in self.server.machine_names:
            return ''
        try:
            ipaddress.ip_address(name or '')
        except ValueError:
            return (f'request for host {host!r} refused (an IP address, a loopback name or this machine\'s name '
                    f'{"/".join(sorted(self.server.machine_names))} only: DNS rebinding guard)')
        return ''

    def _read_json(self):
        if self.headers.get('Transfer-Encoding'):
            raise ValueError('chunked request bodies are not supported: send Content-Length')
        try:
            length = int(self.headers.get('Content-Length') or 0)
        except ValueError:
            raise ValueError(f"bad Content-Length {self.headers.get('Content-Length')!r}") from None
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError(f'request body of {length} bytes refused (0 to {MAX_BODY_BYTES} bytes)')
        raw = self.rfile.read(length) if length else b''
        if len(raw) != length:
            raise ValueError(f'request body ended after {len(raw)} of {length} bytes')
        self._body_unread = False
        if not raw:
            return None
        try:
            return json.loads(raw, parse_constant=_refuse_constant, parse_float=_finite_float)
        except ValueError as exc:
            raise ValueError(f'request body is not JSON: {exc}') from None

    def _send_json(self, status, payload):
        self._send(status, 'application/json; charset=utf-8', _json_bytes(payload), {'Cache-Control': 'no-store'})

    def _send(self, status, content_type, data, headers):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data) if isinstance(data, bytes) else data.nbytes))
        self.send_header('X-Content-Type-Options', 'nosniff')   # a reply is only ever its own content type
        for name, value in headers.items():
            self.send_header(name, value)
        if getattr(self, '_body_unread', False):
            self.close_connection = True
            self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(data)


def _log_implicit_refusal(exc, what):
    """A ValueError / KeyError / ExpressionError still answered as a refusal, but not raised by a `raise` statement of
    open_sol code (the deliberate refusals): raised by the interpreter or a library (a numpy shape mismatch, a missing
    dict key, float('x')), so it may be a bug: its traceback goes to stderr. The page sees the refusal as before (some
    routes rely on implicit refusals: make them explicit `raise`s). File errors are the file system's answers."""
    if not isinstance(exc, EDIT_ERRORS):
        return
    tb = exc.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    if tb is not None:
        filename = os.path.realpath(tb.tb_frame.f_code.co_filename)
        line = linecache.getline(tb.tb_frame.f_code.co_filename, tb.tb_lineno) if tb.tb_lineno else ''
        if filename.startswith(_PACKAGE_PREFIX) and line.split(None, 1)[:1] == ['raise']:
            return
    sys.stderr.write(f'open_sol.web: {what} refused with {type(exc).__name__}: {exc}, raised outside a raise '
                     f'statement of open_sol (a bug, or a refusal to make explicit):\n'
                     f'{"".join(traceback.format_exception(exc))}\n')


def _json_bytes(payload) -> bytes:
    return json.dumps(payload, allow_nan=False, separators=(',', ':')).encode()


def _refuse_constant(name):
    raise ValueError(f'{name} is not JSON (non-finite numbers are refused)')


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f'number {text} is out of range')
    return value


def _client_gone(exc) -> bool:
    """The browser closed the connection (page closed / reloaded) or stopped reading it (SSE write timeout)."""
    return isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError))


class WebServer(ThreadingHTTPServer):
    """The listening socket; app may be set after binding (web.app binds first: a port in use fails before the worker
    and the model load). OSError when the address cannot be bound."""
    daemon_threads = True
    # SO_REUSEADDR lets a restart bind past TIME_WAIT on POSIX; on Windows it would let two servers share a port
    allow_reuse_address = sys.platform != 'win32'

    def __init__(self, app, host, port):
        if ':' in host:
            self.address_family = socket.AF_INET6
        super().__init__((host, port), _Handler)
        self.app = app
        self.loopback_only = host in _LOOPBACK_NAMES
        # Host names of this machine accepted on another bind address (_Handler._host_refusal): its name and that
        # name's first label ('box' of 'box.lan')
        machine = socket.gethostname().lower()
        self.machine_names = frozenset(name for name in (machine, machine.split('.', 1)[0]) if name)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        shown = 'localhost' if host in ('0.0.0.0', '::') else (f'[{host}]' if ':' in host else host)
        return f'http://{shown}:{port}/'
