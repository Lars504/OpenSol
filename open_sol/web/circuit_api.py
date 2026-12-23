"""Photonic circuit view of the browser GUI (static/circuit.js): one circuit per server process
(circuit_document.CircuitDocument), its forms (circuit_forms), runs and results (circuit_results). It is independent of
the model: neither app.document nor the backend worker is touched, so a circuit runs beside a model.

  GET  /api/circuit/catalogue   what does not change: {groups: [{label, components: [{name, label, summary}]}],
                                examples: [{file, title, summary}], grid, sides {side: [x, y] outward}}
  GET  /api/circuit             CircuitDocument.state() + circuit_drawing.drawing() + {analysis, analysis_label,
                                issues: [{level, message, place, form, key}], run: {state: 'idle' | 'running' |
                                'stopping', text}, result: null | {id, current, title}}. issues: of check_circuit now,
                                and of the last run while the circuit is still the one it ran
  GET  /api/circuit/unsaved     {dirty}: asked before Quit
  POST /api/circuit/edit        {op, args} -> {result, revision}: an edit of the drawing, undo or redo (EDITS)
  POST /api/circuit/file        {op: 'new' | 'open' | 'example' | 'save', path} -> {path, note}; 'save' without a path
                                writes the circuit's own file. The page asks about unsaved changes first
  GET  /api/circuit/form/node?path=, POST /api/circuit/form/edit, /api/circuit/form/check
                                as /api/forms (forms_core), paths and keys: circuit_forms
  POST /api/circuit/run         start a calculation of the circuit as it is now; refused while one runs
  POST /api/circuit/stop        drop the running calculation's result. It cannot be interrupted: it goes on to its end
                                on its thread, and only then can another one start
  GET  /api/circuit/result?id=  circuit_results.summary of the result
  POST /api/circuit/plot        {id, key, source, output, window} -> circuit_results.plot, arrays by reference
  POST /api/circuit/save_result {id, folder} -> {folder, files}: a new folder with api.save_circuit_result's files

SSE event `circuit` {revision}: the circuit, its files, a run or a result changed; the page reads GET /api/circuit
again. Requests check the circuit on their own thread, outside every lock."""
import os
import re
import threading
import time
import traceback

from ..app_state.file_rules import next_free_name
from . import circuit_drawing, circuit_forms, circuit_results
from .circuit_document import EXAMPLES, CircuitDocument
from .jsonify import to_jsonable

# op -> the argument names it takes, in the order of the CircuitDocument method of the same name
EDITS = {'add': ('type', 'x', 'y'), 'duplicate': ('names',), 'move': ('instances', 'external_ports'),
         'connect': ('first', 'second'), 'expose': ('port',),
         'remove': ('instances', 'connections', 'external_ports'), 'arrange': (), 'undo': (), 'redo': ()}
_ARGUMENT_TYPES = {'type': str, 'first': str, 'second': str, 'port': str, 'names': list, 'connections': list}


class CircuitRuns:
    """The calculation in progress and the last finished one: at most one of each."""

    def __init__(self, app, document):
        self._app, self.document = app, document
        self._lock = threading.Lock()
        self._job = None                 # {'title', 'dropped', 'started'} while a thread calculates
        self.record = None               # {'id', 'title', 'content', 'result' or None, 'issues', 'seconds'}
        self._count = 0

    def start(self):
        circuit, report = self.document.checked()
        errors = sum(issue['level'] == 'error' for issue in report['issues'])
        if errors:
            raise ValueError(f"The circuit cannot be calculated yet: {errors} problem{'s' if errors > 1 else ''} to "
                             'solve first.')
        with self.document.lock:
            circuit, content = self.document.circuit, self.document.content
        with self._lock:
            if self._job is not None:
                raise ValueError('The stopped calculation is still ending. Start again in a moment.'
                                 if self._job['dropped'] else 'A calculation is already running.')
            self._count += 1
            self._job = job = {'id': self._count, 'title': analysis_label(circuit.analysis.type), 'dropped': False,
                               'started': time.perf_counter()}
        threading.Thread(target=self._calculate, args=(job, circuit, content), name='open_sol-web-circuit',
                         daemon=True).start()

    def _calculate(self, job, circuit, content):
        from ..api.photonic_circuits import CircuitError, issue_dict, run_circuit
        record = {'id': job['id'], 'title': job['title'], 'content': content, 'result': None, 'issues': []}
        try:
            result = run_circuit(circuit)
            record.update(result=result, issues=[issue_dict(issue) for issue in result.issues])
        except CircuitError as error:
            record['issues'] = [issue_dict(issue) for issue in error.issues]
        except Exception as error:   # a bug or no memory: the traceback for us, a line in the view for the user
            self._app.report_error(f'Photonic circuit: {type(error).__name__}: {error}', traceback.format_exc())
            record['issues'] = [{'level': 'error', 'path': ['analysis'],
                                 'message': f'the calculation failed: {type(error).__name__}: {error}'}]
        record['seconds'] = time.perf_counter() - job['started']
        with self._lock:
            self._job = None
            if not job['dropped']:
                self.record = record
        _changed(self._app)

    def stop(self):
        with self._lock:
            if self._job is None:
                raise ValueError('No calculation is running.')
            self._job['dropped'] = True

    def forget(self):
        """Another circuit was opened: drop the result, and the one of a running calculation."""
        with self._lock:
            self.record = None
            if self._job is not None:
                self._job['dropped'] = True

    def state(self) -> dict:
        with self._lock:
            job = self._job
            if job is None:
                return {'state': 'idle', 'text': ''}
            if job['dropped']:
                return {'state': 'stopping', 'text': 'Stopped. It still runs to its end in the background; '
                                                     'a new calculation can start after that.'}
            return {'state': 'running', 'text': f"Calculating: {job['title']}…"}

    def result_of(self, result_id):
        """The record of a result id; ValueError when another one replaced it."""
        record = self.record
        if record is None or record['result'] is None or record['id'] != result_id:
            raise ValueError('This result is no longer there: calculate again.')
        return record


def analysis_label(name) -> str:
    return next((entry['label'] for entry in circuit_drawing.component_catalogue()['analyses']
                 if entry['name'] == name), str(name))


def register(app):
    """Routes of the module docstring. app.circuit_runs: the CircuitRuns with its .document, None before the first
    request (making them imports the api, which would slow every start)."""
    app.circuit_runs, making = None, threading.Lock()
    if 'circuit.js' not in app.static_scripts:
        app.static_scripts.append('circuit.js')

    def runs() -> CircuitRuns:
        with making:
            if app.circuit_runs is None:
                app.circuit_runs = CircuitRuns(app, CircuitDocument())
            return app.circuit_runs

    def changes(answer):
        """A handler that tells every page to read the circuit again."""
        def handler(_app, req):
            reply = answer(runs(), req)
            _changed(app)
            return reply
        return handler

    def file(current, req):
        reply = _file(current.document, _body(req))
        if reply['path']:
            app.app_settings.remember_directory(reply['path'], 'model')
        if req.json['op'] != 'save':
            current.forget()
        return reply

    def run(current, _req):
        current.start()
        return {'ok': True}

    def stop(current, _req):
        current.stop()
        return {'ok': True}

    app.route('GET', '/api/circuit', lambda _app, _req: _view(runs()), exact=True)
    app.route('GET', '/api/circuit/unsaved', lambda _app, _req: {
        'dirty': app.circuit_runs is not None and app.circuit_runs.document.dirty}, exact=True)
    app.route('GET', '/api/circuit/catalogue', lambda _app, _req: _catalogue(), exact=True)
    app.route('POST', '/api/circuit/edit', changes(lambda current, req: _edit(current.document, _body(req))),
              exact=True)
    app.route('POST', '/api/circuit/file', changes(file), exact=True)
    app.route('GET', '/api/circuit/form/node',
              lambda _app, req: circuit_forms.describe_form(runs().document, req.query.get('path')), exact=True)
    app.route('POST', '/api/circuit/form/check',
              lambda _app, req: circuit_forms.check_field(runs().document, _body(req)), exact=True)
    app.route('POST', '/api/circuit/form/edit',
              changes(lambda current, req: circuit_forms.edit_field(current.document, _body(req))), exact=True)
    app.route('POST', '/api/circuit/run', changes(run), exact=True)
    app.route('POST', '/api/circuit/stop', changes(stop), exact=True)
    app.route('GET', '/api/circuit/result', lambda _app, req: _result(runs(), req.query.get('id')), exact=True)
    app.route('POST', '/api/circuit/plot', lambda _app, req: to_jsonable(_plot(runs(), _body(req)), app.arrays),
              exact=True)
    app.route('POST', '/api/circuit/save_result', lambda _app, req: _save_result(app, runs(), _body(req)), exact=True)


def _changed(app):
    app.broadcast('circuit', {'revision': app.circuit_runs.document.revision})


def _body(req) -> dict:
    if not isinstance(req.json, dict):
        raise ValueError('expected a JSON object body')
    return req.json


def _catalogue() -> dict:
    from ..api.photonic_circuits import load_circuit
    catalogue = circuit_drawing.component_catalogue()
    examples = []
    for path in EXAMPLES:
        circuit = load_circuit(path)
        examples.append({'file': path.name, 'title': circuit.title, 'summary': circuit.description.split('\n\n')[0]})
    return {'groups': [{'label': group, 'components': [{key: entry[key] for key in ('name', 'label', 'summary')}
                                                       for entry in catalogue['components'] if entry['group'] == group]}
                       for group in catalogue['groups']],
            'examples': examples, 'grid': circuit_drawing.GRID, 'sides': circuit_drawing.SIDES}


def _view(runs) -> dict:
    document = runs.document
    checked, circuit = None, document.circuit
    while checked is not circuit:         # again when an edit came between
        with document.lock:
            state, circuit, content = document.state(), document.circuit, document.content
        checked, report = document.checked()
    record = runs.record
    current = record is not None and record['content'] == content
    issues = list(report['issues']) if circuit.instances else []      # an empty drawing is no mistake yet
    if current:                           # what only the calculation finds, e.g. light that returns to a laser
        known = {(tuple(issue['path']), issue['message']) for issue in issues}
        issues += [issue for issue in record['issues'] if (tuple(issue['path']), issue['message']) not in known]
    order = {'error': 0, 'warning': 1, 'info': 2}
    issues.sort(key=lambda issue: order[issue['level']])
    shown = []
    for issue in issues:
        place = circuit_forms.issue_place(circuit, issue['path'])
        shown.append({'level': issue['level'], 'message': issue['message'], 'place': place['text'],
                      'form': place['form'], 'key': place['key']})
    return {**state, **circuit_drawing.drawing(circuit, report['ports']), 'issues': shown,
            'analysis': circuit.analysis.type, 'analysis_label': analysis_label(circuit.analysis.type),
            'run': runs.state(),
            'result': None if record is None or record['result'] is None else {
                'id': record['id'], 'current': current, 'title': record['title'],
                'seconds': f"{record['seconds']:.2g} s"}}


def _edit(document, body) -> dict:
    op, args = body.get('op'), body.get('args') or {}
    if op not in EDITS or not isinstance(args, dict) or set(args) != set(EDITS[op]):
        raise ValueError(f'unknown circuit edit {op!r} with arguments {sorted(args)}; there are {EDITS}')
    values = []
    for name in EDITS[op]:
        value = args[name]
        if name in _ARGUMENT_TYPES and not isinstance(value, _ARGUMENT_TYPES[name]):
            raise ValueError(f'{op}: {name} must be a {_ARGUMENT_TYPES[name].__name__}, got {value!r}')
        values.append(value)
    if op == 'move' and not all(isinstance(value, dict) and all(isinstance(place, list) and len(place) == 2
                                                                for place in value.values()) for value in values):
        raise ValueError('move: instances and external_ports must be {name: [x, y]}')
    if op == 'remove' and not (all(isinstance(pair, list) and len(pair) == 2 and all(isinstance(end, str)
                                                                                     for end in pair)
                                   for pair in args['connections'])
                               and all(isinstance(args[name], list) for name in ('instances', 'external_ports'))):
        raise ValueError('remove: names and [first, second] pairs expected')
    result = getattr(document, op)(*values)
    return {'result': result, 'revision': document.revision}


def _file(document, body) -> dict:
    op, path, note = body.get('op'), body.get('path'), ''
    if path is not None and (not isinstance(path, str) or not path.strip()):
        raise ValueError(f'path must be a file name, got {path!r}')
    if op == 'new':
        document.new()
    elif op in ('open', 'example') and path is None:
        raise ValueError('choose a file')
    elif op == 'open':
        note = document.open(path)
    elif op == 'example':
        document.open_example(path)
    elif op == 'save':
        document.save(path)
    else:
        raise ValueError(f"unknown file operation {op!r}: 'new', 'open', 'example' or 'save'")
    return {'path': document.path or '', 'note': note}


def _result(runs, result_id) -> dict:
    if not str(result_id).isdigit():
        raise ValueError(f'id must be a number, got {result_id!r}')
    record = runs.result_of(int(result_id))
    return {'id': record['id'], 'title': record['title'], **circuit_results.summary(record['result'])}


def _plot(runs, body) -> dict:
    record = runs.result_of(body.get('id'))
    return {'id': record['id'], **circuit_results.plot(record['result'], body.get('key'), body.get('source') or '',
                                                       body.get('output') or '', body.get('window'))}


def _save_result(app, runs, body) -> dict:
    from ..api.photonic_circuits import save_circuit_result
    record, folder = runs.result_of(body.get('id')), body.get('folder')
    if not isinstance(folder, str) or not os.path.isdir(folder):
        raise ValueError(f'there is no folder {folder!r}')
    stem = os.path.splitext(runs.document.state()['file_name'])[0]
    name = next_free_name(folder, re.sub(r'\W+', '_', f'{stem}_{record["result"].analysis}'))
    paths = save_circuit_result(record['result'], os.path.join(folder, name))
    app.app_settings.remember_directory(os.path.join(folder, name), 'export')
    return {'folder': os.path.join(folder, name), 'files': [path.name for path in paths]}
