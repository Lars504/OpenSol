"""Self-test checks of the web package that need no browser and no model run (CPU, seconds): the photonic circuit view's
requests, answered by its handlers on a stand-in for server.WebApp. The SelfTestCases that run them live in
model.selftests_analytic, which passes its SubChecks."""
import json
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..core.constants import C0

_RUN_TIMEOUT = 60.0      # s, of one small circuit


class _App:
    """What circuit_api.register and its handlers use of server.WebApp."""

    def __init__(self):
        from . import circuit_api
        from .jsonify import ArrayStore
        self.arrays, self.static_scripts, self.errors = ArrayStore(), [], []
        self.app_settings = SimpleNamespace(remember_directory=lambda path, kind: None)
        self._routes, self._changed = {}, threading.Event()
        circuit_api.register(self)

    def route(self, method, path, handler, exact=False):
        self._routes[method, path] = handler

    def broadcast(self, event_type, data):
        self._changed.set()

    def report_error(self, message, details=''):
        self.errors.append(f'{message}\n{details}')

    def get(self, path, /, **query):
        """The reply as the browser reads it; TypeError / ValueError for one that JSON cannot hold."""
        return self._answer('GET', path, query, None)

    def post(self, path, /, **body):
        return self._answer('POST', path, {}, body)

    def _answer(self, method, path, query, body):
        reply = self._routes[method, f'/api/circuit{path}'](self, SimpleNamespace(query=query, json=body))
        return json.loads(json.dumps(reply, allow_nan=False))

    def edit(self, op, **args):
        return self.post('/edit', op=op, args=args)['result']

    def array(self, reference):
        return self.arrays.get(reference['$array'])

    def calculate(self) -> dict:
        """Run the circuit and wait for its end; the view then."""
        self.post('/run')
        while True:
            self._changed.clear()
            view = self.get('')
            if view['run']['state'] == 'idle':
                return view
            if not self._changed.wait(_RUN_TIMEOUT):
                raise TimeoutError(f'the circuit still runs after {_RUN_TIMEOUT} s')


def check_circuit_view_edits(checks):
    """Open, draw, refuse, undo, rename, find a problem, save."""
    from .circuit_document import EXAMPLES, file_parameters
    app = _App()
    checks.add('no circuit is made before the first look', app.get('/unsaved') == {'dirty': False}
               and app.circuit_runs is None)
    offered = app.get('/catalogue')['examples']
    for example in offered:
        app.post('/file', op='example', path=example['file'])
        errors = [issue['message'] for issue in app.get('')['issues'] if issue['level'] == 'error']
        checks.add(f"{example['file']} can run", not errors, value=errors)
    checks.add('every example is offered', len(offered) == len(EXAMPLES) > 0)

    app.post('/file', op='example', path=EXAMPLES[0].name)             # the ring filter
    document, start = app.circuit_runs.document, app.get('')
    checks.add('an example is an unsaved copy', start['path'] == '' and not start['dirty'])
    name = app.edit('add', type='waveguide', x=503.0, y=98.0)
    added = next(item for item in app.get('')['instances'] if item['name'] == name)
    checks.add('placed on the grid', (added['x'], added['y']) == (500.0, 100.0), value=[added['x'], added['y']])
    app.edit('connect', first='ring_1.through', second=f'{name}.in')
    joined, revision = app.get(''), document.revision
    checks.add('connecting takes the external port away', len(joined['connections']) == 1
               and [port['name'] for port in joined['external_ports']] == ['input', 'drop', 'add'])
    checks.add_raises('a used port is refused', lambda: app.edit('connect', first='ring_1.through',
                                                                 second=f'{name}.out'))
    checks.add('a refusal changes nothing', document.revision == revision)
    app.edit('undo')
    app.edit('undo')
    undone = app.get('')
    checks.add('undo brings the drawing back', not undone['dirty']
               and all(undone[key] == start[key] for key in ('instances', 'connections', 'external_ports')))

    app.post('/form/edit', path=['circuit'], edit='field', args={'key': 'param.coupling.name', 'text': 'share'})
    ring = document.circuit.instance('ring_1')
    checks.add('renaming a parameter renames its uses', ring.parameters['coupling'] == 'share',
               value=ring.parameters['coupling'])
    reply = app.post('/form/edit', path=['instance', 'ring_1'], edit='field', args={'key': 'name', 'text': 'ring_2'})
    checks.add('renaming a component', reply.get('selected') == ['instance', 'ring_2']
               and app.get('')['external_ports'][0]['port'] == 'ring_2.in')
    document.edit('test', lambda circuit: circuit.instance('ring_2').parameters.update(coupling='missing_name'))
    errors = [issue for issue in app.get('')['issues'] if issue['level'] == 'error']
    checks.add('a problem names its field', any(issue['form'] == ['instance', 'ring_2']
                                                and issue['key'] == 'parameters.coupling' for issue in errors),
               value=[issue['place'] for issue in errors])
    checks.add_raises('a circuit with a problem does not run', lambda: app.post('/run'))

    parameter = file_parameters('s_parameter_file')[0]
    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder) / 'one' / 'data' / 'part.s2p'
        data.parent.mkdir(parents=True)
        (Path(folder) / 'two').mkdir()
        part = app.edit('add', type='s_parameter_file', x=0.0, y=300.0)
        document.edit('test', lambda circuit: circuit.instance(part).parameters.update({parameter: str(data)}))
        stored = {}
        for name in ('one', 'two'):
            saved = app.post('/file', op='save', path=str(Path(folder) / name / 'circuit'))['path']
            items = json.loads(Path(saved).read_text(encoding='utf-8'))['instances']
            stored[name] = next(item for item in items if item['name'] == part)['parameters'][parameter]
        checks.add('file names below the circuit are relative, others whole',
                   stored['one'] == 'data/part.s2p' and Path(stored['two']) == data, value=stored)
        checks.add('saved', not app.get('')['dirty'] and app.get('')['file_name'] == 'circuit.json')


def check_circuit_view_results(checks):
    """Run a spectrum and a data link, read their numbers and plots, save."""
    from .circuit_document import EXAMPLES
    from .circuit_results import thin
    wave = np.sin(np.linspace(0.0, 700.0, 100_003)) + np.linspace(0.0, 1.0, 100_003) ** 3
    index = thin(wave, 0, wave.size, 500)
    checks.add('thinning keeps extremes and ends', {0, wave.size - 1, int(np.argmax(wave)), int(np.argmin(wave))}
               <= set(index.tolist()) and index.size <= 1004 and bool(np.all(np.diff(index) > 0)), value=index.size)

    app = _App()
    app.post('/file', op='example', path=EXAMPLES[0].name)             # the ring filter
    view = app.calculate()
    checks.add('the spectrum ran', view['result'] is not None and view['result']['current'],
               value=[issue['message'] for issue in view['issues']] + app.errors)
    if view['result'] is None:
        return
    number, result = view['result']['id'], app.circuit_runs.record['result']
    drop = result.transmission('drop', 'input')
    shown = app.post('/plot', id=number, key='spectrum', source='input', output='drop', window=None)
    x, y = (app.array(shown['series'][0][axis]) for axis in 'xy')
    checks.add('wavelengths rise', bool(np.all(np.diff(x) > 0)))
    checks.add_error('the highest value stays', abs(np.nanmax(y) - 10.0 * np.log10(np.max(drop))), 1e-9)
    wavelengths = C0 / result.sparameters.frequency[::-1] * 1e9
    inside = (wavelengths[1000], wavelengths[1100])
    zoomed = app.array(app.post('/plot', id=number, key='spectrum', source='input', output='drop',
                                window=list(inside))['series'][0]['x'])
    checks.add('a zoom reads every point', int(np.sum((zoomed >= inside[0]) & (zoomed <= inside[1]))) == 101)
    app.edit('move', instances={'ring_1': [300.0, 200.0]}, external_ports={})
    checks.add('moving keeps the result', app.get('')['result']['current'])

    app.post('/file', op='example', path=EXAMPLES[1].name)             # the fibre link
    checks.add('another circuit drops the result', app.get('')['result'] is None)
    document = app.circuit_runs.document
    document.edit('test', lambda circuit: circuit.analysis.link.update(pattern_order=7))
    view = app.calculate()
    checks.add('the data link ran', view['result'] is not None,
               value=[issue['message'] for issue in view['issues']] + app.errors)
    if view['result'] is None:
        return
    number = view['result']['id']
    summary = app.get('/result', id=str(number))
    rows = {row['label'] for group in summary['groups'] if group['title'] == 'receiver_1' for row in group['rows']}
    checks.add('numbers of the receiver', {'Bit error rate', 'Mean light'} <= rows, value=sorted(rows))
    checks.add('light on every optical connection', len(summary['powers']) == 4, value=len(summary['powers']))
    for choice in summary['views']:
        reply = app.post('/plot', id=number, key=choice['key'], source='', output='', window=None)
        arrays = ([app.array(reply['image']['data'])] if reply['image']
                  else [app.array(item[axis]) for item in reply['series'] for axis in 'xy'])
        checks.add(f"plot {choice['key']}", bool(arrays) and all(array.size and np.any(np.isfinite(array))
                                                                 for array in arrays))
    app.edit('add', type='termination', x=0.0, y=400.0)
    old = app.get('')['result']['current']
    app.edit('undo')
    checks.add('a changed circuit outdates the result, undo brings it back', not old
               and app.get('')['result']['current'])
    with tempfile.TemporaryDirectory() as folder:
        saved = app.post('/save_result', id=number, folder=folder)
        checks.add('saved into a new folder', 'circuit_result.json' in saved['files']
                   and all((Path(saved['folder']) / name).is_file() for name in saved['files']), value=saved['files'])
        from ..api.circuit_page import write_circuit_page
        text = Path(write_circuit_page(document.circuit, app.circuit_runs.record['result'],
                                       Path(folder) / 'page.html')).read_text(encoding='utf-8')
        checks.add('page with the eye diagram, curves and numbers', all(part in text for part in (
            '<h3>receiver_1', '<svg', 'Error rate over the sampling time', 'Mean received power')))
