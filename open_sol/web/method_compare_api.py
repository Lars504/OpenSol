"""Compare methods routes of the browser GUI (static/method_compare.js, opened by the solve flow): the choices of one
solver box of the model, run one after the other in processes of their own (method_compare.runner) while the GUI stays
usable, with their times, memory and results. One comparison at a time; it works on a copy of the model and changes
nothing in the document, except on 'Use this method'. Its files are in a temporary folder until this server ends or the
next comparison starts; Save copies the report.

  GET  /api/method_compare?step=KEY     {title, intro, in_use, groups: [{label, choices: [{row, text, note, checked,
                                        enabled}]}], fields: [{key, label, hint, tip, value}],
                                        texts: {setup | button: label}}
  GET  /api/method_compare/state        {step, state: '' | 'planning' | 'confirm' | 'running' | 'finished' |
                                        'cancelled' | 'failed', busy, message, bad, progress, columns,
                                        sections: [{title, rows: [{name, label, cells, level, best, note,
                                        use: {row} | null, use_tip}]}], conclusion: [text], page}
  POST /api/method_compare/start {step, rows, fields: {key: text}, confirmed}   plans and starts; refused while a run or
                                        a comparison is going on. A long series stops at state 'confirm' until it is
                                        sent again with confirmed
  POST /api/method_compare/cancel       ends the running case and the rest
  POST /api/method_compare/use {row}    gives the box that solver in the document (one undoable edit)
  POST /api/method_compare/save {folder}   copies compare.json / .csv / .html into a folder
  GET  /api/method_compare/page         compare.html
A POST that is refused answers {refused: text}. The SSE event 'method_compare' {revision} says that
the state changed."""
import atexit
import shutil
import tempfile
import threading
import traceback
from pathlib import Path

from ..model.expressions import error_message
from ..model.schema import solver_backend

ROUTE_PREFIX = '/api/method_compare'
EVENT = 'method_compare'
SCRIPT = 'method_compare.js'
_END_SECONDS = 10.0   # for the running case to stop when the server ends
_WORKING = ('planning', 'running')
_BACKEND_LABELS = {'cpu': 'On the processor', 'gpu': 'On the graphics card'}
_TEXTS = {'setup': 'Methods and settings', 'start': 'Start', 'confirm': 'Start all of them', 'cancel': 'Cancel',
          'page': 'Open as a page', 'save': 'Save…', 'use': 'Use this method', 'close': 'Close'}
_INTRO = ('Runs the model once for every method ticked here, one after the other, each in a program of its own, and '
          'compares time, memory and results with the model as it is now. The model does not change.')
_FIELDS = (
    {'key': 'meshes', 'label': 'Mesh sizes', 'value': '1',
     'hint': '1, 2, 4 = finer by that factor',
     'tip': 'Factors every cell size is divided by.\n\n- 1: the mesh of the model.\n- 1, 2: also a mesh twice as fine '
            '(8 times the cells in 3D).\n- Three or more, e.g. 1, 2, 4, also show how time and memory grow with the '
            'mesh.\n\nA method that fails, does not converge or is much slower on one mesh is not run on the finer '
            'ones.'},
    {'key': 'repeats', 'label': 'Timed runs', 'value': '1',
     'tip': 'Runs per method after the first one, which also loads the program parts and is not counted. More runs '
            'show how much the times scatter.'},
    {'key': 'timeout', 'label': 'Time limit (s)', 'value': '600',
     'tip': 'A method still running after this many seconds is stopped. One that takes over 5 times as long as the '
            'fastest, and over 30 s, is stopped too.'})


def register(app):
    routes = _Routes(app)
    app.route('GET', ROUTE_PREFIX, routes.choices, exact=True)
    app.route('GET', ROUTE_PREFIX + '/state', routes.state, exact=True)
    app.route('GET', ROUTE_PREFIX + '/page', routes.page, exact=True)
    for name in ('start', 'cancel', 'use', 'save'):
        app.route('POST', f'{ROUTE_PREFIX}/{name}', _answered(getattr(routes, name)), exact=True)
    if SCRIPT not in app.static_scripts:
        app.static_scripts.append(SCRIPT)


def _answered(handler):
    """The handler with its refusals (ValueError) as {'refused': text}: shown in the dialog, no failed request."""
    def answer(app, req):
        try:
            return handler(app, req)
        except ValueError as error:
            return {'refused': error_message(error)}
    return answer


class _Routes:
    """The one comparison of this server. Its fields are read and set under `_lock`, which is never held while the
    document lock is taken or a case runs."""

    def __init__(self, app):
        self._app, self._lock = app, threading.Lock()
        self._state, self._message, self._step = '', '', ''
        self._comparison = None      # the last planned one
        self._cancel = threading.Event()
        self._folder = None          # Path of its files
        self._generation = None      # document it was planned from
        self._revision = 0
        self._thread = None
        atexit.register(self._end)

    # ---- the choices ----
    def choices(self, app, req):
        from ..core.backend import cupy_installed
        from ..method_compare.catalog import box_choices, find_box
        with app.doc_lock:
            spec = app.document.spec.copy()
        box = find_box(spec, app.registry, req.query.get('step', ''))
        own = solver_backend(spec)
        backends = [own] + [name for name in ('cpu', 'gpu') if name != own and (name == 'cpu' or cupy_installed())]
        choices, not_offered = box_choices(spec, app.registry, box, backends, ask_device=False)
        groups = []
        for backend in backends:
            groups.append({'label': _BACKEND_LABELS[backend], 'choices': [
                {'row': choice.row, 'text': choice.text, 'enabled': not choice.reason and not choice.in_use,
                 'checked': choice.in_use or not (choice.reason or choice.on_request) and backend == own,
                 'note': choice.label + (': in use now, always runs' if choice.in_use else
                                         '' if not choice.reason else ': ' + choice.reason.split('\n')[0]),
                 'tip': choice.reason or choice.label}
                for choice in choices if choice.backend == backend]})
        unfit = [f"{entry['text']}: {entry['reason']}" for entry in not_offered if entry['backend'] == own]
        return {'step': box.key, 'title': f'Compare methods: {box.title}', 'intro': _INTRO,
                'in_use': f"In use: {box.in_use_text}{' (Automatic)' if box.automatic else ''}", 'groups': groups,
                'unfit': {'label': f'Not for this step ({len(unfit)})', 'texts': unfit}, 'fields': list(_FIELDS),
                'texts': dict(_TEXTS)}

    # ---- the comparison ----
    def start(self, app, req):
        from ..method_compare.catalog import find_box
        values = req.json or {}
        step, fields = str(values.get('step') or ''), values.get('fields') or {}
        if values.get('confirmed'):
            with self._lock:
                if self._state != 'confirm':
                    raise ValueError('there is no comparison waiting to start')
            self._refuse_during_run(app)
            self._launch(self._run)
            return {'ok': True}
        settings = _settings([str(row) for row in values.get('rows') or ()], fields)
        with self._lock:
            if self._state in _WORKING:
                raise ValueError('a comparison is running: cancel it first')
        self._refuse_during_run(app)
        with app.doc_lock:
            document = app.document
            errors = sum(1 for issue in document.issues() if issue.level == 'error')
            if errors:
                raise ValueError(f'{errors} validation error{"s" if errors != 1 else ""}: fix them before comparing')
            spec, name, generation = document.spec.copy(), document.path or 'Untitled model', app.document_generation
            source = document.run_origin()
        find_box(spec, app.registry, step)
        with self._lock:
            self._comparison, self._generation, self._step = None, generation, step
        self._launch(self._plan, spec, name, None if source is None else source.file, step, settings)
        return {'ok': True}

    @staticmethod
    def _refuse_during_run(app):
        with app.doc_lock:
            if app.pump.busy:
                raise ValueError('a run is going on: the times of both would be wrong. Compare when it has ended')

    def _launch(self, target, *args):
        with self._lock:
            if self._state in _WORKING:
                raise ValueError('a comparison is running: cancel it first')
            self._cancel, self._message = threading.Event(), ''
            self._state = 'running' if target == self._run else 'planning'
        self._tell()
        self._thread = threading.Thread(target=self._guarded, args=(target, *args), daemon=True,
                                        name='open_sol-method-compare')
        self._thread.start()

    def _guarded(self, target, *args):
        try:
            target(*args)
        except ValueError as error:   # what the comparison refuses
            self._set('failed', error_message(error))
        except Exception as error:
            self._set('failed', f'{type(error).__name__}: {error}')
            self._app.report_error(f'Compare methods: {error}', traceback.format_exc())

    def _plan(self, spec, name, model_file, step, settings):
        from ..method_compare.runner import Comparison
        comparison = Comparison(spec, step, settings, self._app.registry, name,
                                on_change=lambda _comparison: self._tell(),
                                disturbed=lambda: bool(self._app.pump.busy), ask_device=False,
                                model_file=model_file)
        with self._lock:
            cancelled = self._cancel.is_set()
            self._comparison = None if cancelled else comparison
        if cancelled:
            self._set('cancelled')
        elif comparison.long_reason():
            self._set('confirm')
        else:
            self._set('running')
            self._run()

    def _run(self):
        folder = Path(tempfile.mkdtemp(prefix='open_sol_compare_'))
        with self._lock:
            old, self._folder, comparison, cancel = self._folder, folder, self._comparison, self._cancel
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
        try:
            record = comparison.run(folder, cancel)
        finally:
            self._app.broadcast('run_history', {})   # every case that ended is in the run history
        self._set(record['state'])

    def _set(self, state, message=''):
        with self._lock:
            self._state, self._message = state, message
        self._tell()

    def _tell(self):
        with self._lock:
            self._revision += 1
            revision = self._revision
        self._app.broadcast(EVENT, {'revision': revision})

    def cancel(self, app, req):
        del app, req
        with self._lock:
            waiting, working = self._state == 'confirm', self._state in _WORKING
            self._cancel.set()
        if waiting:
            self._set('')
        elif not working:
            raise ValueError('no comparison is running')
        return {'ok': True}

    def _end(self):
        """At the end of the server: the running case stops, then its files go."""
        self._cancel.set()
        if self._thread is not None:
            self._thread.join(_END_SECONDS)
        if self._folder is not None:
            shutil.rmtree(self._folder, ignore_errors=True)

    # ---- what is shown ----
    def state(self, app, req):
        del app, req
        from ..method_compare import report
        with self._lock:
            state, message, comparison, step = self._state, self._message, self._comparison, self._step
            folder, own_document = self._folder, self._generation == self._app.document_generation
        payload = {'step': step, 'state': state, 'busy': state in _WORKING, 'message': message, 'progress': '',
                   'bad': state == 'failed', 'columns': [], 'sections': [], 'conclusion': [], 'page': False}
        if state == 'planning':
            payload['message'] = 'Checking the methods on this model…'
        if comparison is None:
            return payload
        record = comparison.record
        if state == 'confirm':
            _in_use, *lines = report.plan_lines(record, comparison.planned, comparison.estimated_seconds())
            payload['message'] = '\n'.join([f'This is a long series ({comparison.long_reason()}):', *lines])
            return payload
        cases = record['cases']
        n_done = sum(1 for case in cases if case['status'] not in ('planned', 'running'))
        running = next((case for case in cases if case['status'] == 'running'), None)
        if state == 'running':
            size = '' if running is None or len(record['sizes']) == 1 else (
                f", {record['sizes'][running['size']]['label']}")
            payload['progress'] = f'{n_done} of {len(cases)} cases done' + (
                f"; running: {running['text']}{size}" if running else '')
        payload.update(columns=list(report.TABLE_COLUMNS),
                       conclusion=report.conclusion(record, plain=True)['text'],
                       page=folder is not None and (folder / report.PAGE_FILE).is_file() and state != 'running')
        rows = report.table(record)
        for index, size in enumerate(record['sizes']):
            payload['sections'].append({
                'title': (report.size_title(size) if len(record['sizes']) > 1 or size['cells'] or size['elements']
                          else ''),
                'rows': [{'name': row['text'], 'label': row['texts'][0], 'cells': row['texts'][1:],
                          'level': row['level'], 'best': row['best'], 'note': row['reason'],
                          **self._use_of(record, cases[row['number']], own_document)}
                         for row in rows if row['size'] == index]})
        return payload

    @staticmethod
    def _use_of(record, case, own_document) -> dict:
        """{'use': the row name or None, 'use_tip': what the button does, or why it is not there}."""
        from ..method_compare import report
        if case['choice'] is None or not report.is_same(case) or record['state'] == 'running':
            return {'use': None, 'use_tip': ''}
        own = next(item['backend'] for item in record['cases'] if item['baseline'])
        if not own_document:
            return {'use': None, 'use_tip': 'Another model is open now.'}
        if case['backend'] != own:
            return {'use': None, 'use_tip': "Runs elsewhere than the model: change 'Backend' in the solver settings "
                                            'first (it moves the whole model).'}
        return {'use': case['choice'], 'use_tip': 'Adds this solver to the model and gives it to this step (Undo '
                                                  'takes it back).'}

    def page(self, app, req):
        del app, req
        from ..method_compare.report import PAGE_FILE
        with self._lock:
            folder = self._folder
        if folder is None or not (folder / PAGE_FILE).is_file():
            raise ValueError('there is no comparison to show')
        return 'text/html; charset=utf-8', (folder / PAGE_FILE).read_bytes()

    def save(self, app, req):
        del app
        from ..method_compare import report
        with self._lock:
            folder = self._folder
        target = Path(str((req.json or {}).get('folder') or ''))
        if folder is None:
            raise ValueError('there is no comparison to save')
        if not target.is_absolute() or not target.is_dir():
            raise ValueError(f"'{target}' is no folder")
        names = [name for name in (report.JSON_FILE, report.CSV_FILE, report.PAGE_FILE) if (folder / name).is_file()]
        taken = [name for name in names if (target / name).exists()]
        if taken:
            raise ValueError(f"{target} already holds {', '.join(taken)}: choose another folder")
        for name in names:
            shutil.copyfile(folder / name, target / name)
        return {'text': f"Saved {', '.join(names)} in {target}"}

    def use(self, app, req):
        """Gives the box of the document the solver of a compared choice: an equal solver node, else a new one."""
        from ..model.spec import SolverSpec
        row = str((req.json or {}).get('row') or '')
        with self._lock:
            comparison, generation = self._comparison, self._generation
        if comparison is None:
            raise ValueError('there is no comparison')
        choice = next((item for item in comparison.record['choices'] if item['row'] == row), None)
        if choice is None:
            raise ValueError(f"the comparison has no method '{row}'")
        box = comparison.box
        with app.doc_lock:
            if generation != app.document_generation:
                raise ValueError('another model is open now')
            document = app.document
            if box.physics not in [physics.name for physics in document.spec.physics]:
                raise ValueError(f"the model has no physics '{box.physics}' any more")
            if solver_backend(document.spec) != choice['backend']:
                raise ValueError('this method runs elsewhere than the model')
            wanted = SolverSpec('', choice['solver_type'], dict(choice['settings']))
            used = next((node.name for node in document.spec.solvers
                         if (node.type, node.settings) == (wanted.type, wanted.settings)), None)
            name, index, taken = used or wanted.type, 1, {node.name for node in document.spec.solvers}
            while used is None and name in taken:
                index += 1
                name = f'{wanted.type}_{index}'

            def assign(spec):
                if used is None:
                    spec.solvers.append(SolverSpec(name, wanted.type, dict(wanted.settings)))
                spec.physics_by_name(box.physics).solvers[box.role] = name
            document.mutate('all', assign, label=f'Use {choice["label"]} for {box.title}')
        return {'text': f"{box.title} now uses {choice['text']} (solver '{name}')"}


def _settings(rows, fields):
    """runner.Settings of the ticked rows and the texts of the fields."""
    from ..method_compare.runner import Settings
    from ..method_compare.targets import sizes_of
    if not rows:
        raise ValueError('tick at least one method to compare with the one in use')
    known = {field['key'] for field in _FIELDS}
    if set(fields) - known:
        raise ValueError(f"unknown fields {', '.join(sorted(set(fields) - known))}")
    texts = {field['key']: str(fields.get(field['key'], field['value'])).strip() for field in _FIELDS}
    try:
        factors = [float(text) for text in texts['meshes'].replace(',', ' ').split()]
    except ValueError as error:
        raise ValueError('Mesh sizes: give numbers, e.g. 1, 2, 4') from error
    try:
        repeats, timeout = int(texts['repeats']), float(texts['timeout'])
    except ValueError as error:
        raise ValueError('Timed runs: give a whole number; Time limit: a number of seconds') from error
    names = [row if row.endswith('@gpu') else f'{row} @cpu' for row in rows]   # catalog.row_of names the card only
    return Settings(backends=tuple(sorted({name.rpartition('@')[2] for name in names})), choices=tuple(names),
                    sizes=tuple(sizes_of(factors)), repeats=repeats, timeout=timeout)
