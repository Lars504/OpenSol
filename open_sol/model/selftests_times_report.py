"""CPU self-test of times_report: the times file of a self-test and the tables of the command `times`, on made-up run
summaries with known times (no model runs)."""
import copy
import json
import math
import os
import tempfile
import threading
from unittest import mock
from pathlib import Path

from .schema import SelfTestCase
from .selftest_helpers import SubChecks, no_runs

_STEP = 'solver:heat:linear'
_SOLVE = 'solvers / heat / roles / linear / counters / solve_seconds'
_FACTOR = 'solvers / heat / roles / linear / counters / factorize_seconds'


def _summary(unknowns, factor=1.0, iterations=20, price=3.0, sizes=None):
    """A run whose set-up takes 1e-8 n^1.5 s, an iteration 1e-6 n s (x factor), estimated `price` times too short."""
    def phase(calls, seconds, clock='exact'):
        return {'calls': calls, 'seconds': seconds, 'build_seconds': 0.0, 'clock': clock}

    def check(size):
        def item(label, unit, group, seconds, count):
            return {'label': label, 'unit': unit, 'count_kind': 'exact', 'predicted_count': count,
                    'measured_count': count, 'count_ratio': 1.0, 'predicted_seconds_per_unit': seconds / price / count,
                    'group': group, 'role': 'linear', 'unknowns': size, 'entries': 5 * size, 'dearest_price': 'Spmv'}
        times = {_SOLVE: ("physics 'heat': CG iterations", 'iteration', 1e-6 * size * iterations * factor, iterations),
                 _FACTOR: ("physics 'heat': CG setup", 'setup', 1e-8 * size ** 1.5, 1)}
        return ([item(label, unit, group, seconds / (factor if group == _SOLVE else 1.0), count)
                 for group, (label, unit, seconds, count) in times.items()],
                [{'group': group, 'items': [label], 'estimated_seconds': seconds / price / (
                    factor if group == _SOLVE else 1.0), 'measured_seconds': seconds, 'seconds_at_build': 0.0}
                 for group, (label, _unit, seconds, _count) in times.items()])
    solve, setup = 1e-6 * unknowns * iterations * factor, 1e-8 * unknowns ** 1.5
    if sizes is None:
        items, groups = check(unknowns)
        runs = {}
    else:
        items, groups, entries = [], check(unknowns)[1], []
        for size in sizes:
            own_items, own_groups = check(size)
            items += [dict(item, label=f"n = {size}: {item['label']}") for item in own_items]
            entries.append({'label': f'n = {size}', 'groups': own_groups})
        runs = {'runs': entries}
    phases = {'model': {'loading program parts': phase(3, 2.0), 'validation': phase(1, 0.1)},
              _STEP: {'set-up': phase(1, setup), 'solve': phase(1, solve), 'tiny one': phase(1, 1e-6),
                      'tiny two': phase(1, 2e-6)},
              'work:heat': {'step': phase(1, 0.4)}}
    steps = {key: {'seconds': sum(item['seconds'] for item in found.values()), 'phases': found}
             for key, found in phases.items()}
    wall = sum(entry['seconds'] for entry in steps.values()) + 0.4
    return {'status': 'completed', 'message': '', 'model': {'study_type': 'stationary'}, 'build': {'n_cells': unknowns},
            'meshes': [{'name': 'mesh', 'kind': 'tensor', 'shape': [unknowns // 10, 10], 'elements': None,
                        'cells': unknowns, 'physics': ['heat']}], 'ticks': 1, 'tick_unit': 'step',
            'solvers': {'heat': {'roles': {'linear': {
                'type': 'pcg', 'solver': None, 'backend': 'cpu', 'precision': 'double',
                'settings': {'precision': 'double', 'preconditioner': 'multigrid', 'tolerance': 1e-8},
                'counters': {'solves': 1, 'cg_iterations': iterations, 'factorizations': 1, 'unconverged_solves': 0,
                             'multigrid_device_bytes': 100 * unknowns}}}, 'counters': {}}},
            'time_check': {'profile': {'key': 'x', 'backend': 'cpu', 'date': '', 'quick': False, 'outdated': False},
                           'study_seconds': solve + setup, 'predicted_seconds': (solve + setup) / price,
                           'not_estimated': [], 'groups': groups, 'items': items, **runs},
            'run_times': {'version': 1, 'level': 'basic', 'backend': 'cpu', 'wall_seconds': wall,
                          'not_covered_seconds': 0.4, 'parts': {'study': {'seconds': wall, 'not_covered_seconds': 0.4}},
                          'steps': steps, 'passes': [], 'memory': {'host': None, 'steps': {_STEP: {
                              'device_peak_bytes': 7}}}, 'machine': None,
                          'first_call': {'imports_seconds': 2.0, 'graph_captures': None}, 'functions': {}, 'repeats': [],
                          'later_key': {'kept': 1}}}


def _write_session(folder, runs, reused=(), all_ran=True):
    """One selftest call with a test per (name, summary) -> what TimesLog.end tells."""
    from ..times_report.records import EXAMPLE, SELFTEST, TimesLog, run_record
    log = TimesLog(folder, 'named', 'basic', False, {'numpy': '2'})
    for name, summary in runs:
        entry = {'status': 'completed', 'wall_time': 1.0, 'out_dir': str(folder / name),
                 'times': run_record(summary, {'heat': 'heat_transfer'})}
        log.add(EXAMPLE if name.endswith('.json') else SELFTEST, name, {'status': 'passed', 'wall_time': 3.0},
                [(None, 'run', str(folder / name / 'model.json'), entry)])
    return log.end(reused, all_ran)


def _check_record(checks):
    from ..times_report.records import run_record
    summary = _summary(10_000, sizes=(1000, 10_000))
    summary['run_times']['steps'][_STEP]['phases']['solve']['cpu_seconds'] = 0.7
    before = copy.deepcopy(summary)
    record = run_record(summary, {'heat': 'heat_transfer'})
    step = record['steps'][_STEP]
    checks.add('record_leaves_the_summary', summary == before)
    checks.add_relative('record_keeps_the_seconds', sum(phase['seconds'] for phase in step['phases'].values()),
                        step['seconds'], 1e-4)
    checks.add('record_sums_small_phases', step['phases']['small phases']['calls'] == 2 and len(step['phases']) == 3)
    checks.add('record_passes_new_keys', record['later_key'] == {'kept': 1} and step['device_peak_bytes'] == 7
               and step['phases']['solve']['cpu_seconds'] == 0.7)
    sizes = [(group['timer'], group['unknowns'], group['measured_seconds']) for group in record['estimate']['groups']]
    checks.add('record_tells_sizes_apart', sorted(sizes) == [
        ('factorize_seconds', 1000, 0.00031623), ('factorize_seconds', 10_000, 0.01),
        ('solve_seconds', 1000, 0.02), ('solve_seconds', 10_000, 0.2)], sizes)


def _check_tables(checks, folder):
    from ..times_report import output, records, tables
    sizes = (20_000, 40_000, 80_000, 160_000, 320_000, 640_000)
    runs = [(f'case_{index}', _summary(size)) for index, size in enumerate(sizes)]
    runs += [('slow.json', _summary(160_000, factor=6.0)), ('many', _summary(80_000, iterations=900)),
             ('short', _summary(100))]
    _write_session(folder, runs)
    times = records.read(folder)
    report = tables.build(times)
    entries = report['tables']

    def row(name, **wanted):
        return next((row for row in entries[name]['rows'] if all(row[key] == value for key, value in wanted.items())), {})
    overview = report['overview']
    checks.add('sums', overview['runs'] == 8 and overview['short_runs'] == 1 and overview['first_imports_seconds'] == 18.0
               and overview['groups']['example']['runs'] == 1 and overview['check_seconds'] == 18.0, overview)
    total = sum(entry['seconds'] for entry in entries['steps']['rows'])
    checks.add_relative('steps_add_up_to_the_runs', total, overview['seconds'], 1e-3)
    slow = entries['slower_than_peers']['rows']
    checks.add('slowest_first', len(slow) == 1 and slow[0]['run'] == 'slow.json/run' and slow[0]['peers'] >= 4
               and math.isclose(slow[0]['ratio'], 6.0, rel_tol=1e-3)
               and math.isclose(slow[0]['gain_seconds'], 16.0, rel_tol=1e-3), slow)
    method = 'pcg multigrid, double, cpu'
    checks.add('largest_step', entries['largest']['rows'][0]['run'] == 'many/run'
               and entries['solvers']['rows'][0]['method'] == method, entries['solvers']['rows'])
    growth = {phase: row('scaling', what=method, phase=phase) for phase in ('set-up', 'solve')}
    checks.add('exponents', math.isclose(growth['set-up'].get('exponent') or 0.0, 1.5, abs_tol=0.02)
               and math.isclose(growth['solve'].get('exponent') or 0.0, 1.0, abs_tol=0.02)
               and growth['solve']['dimensions'] == 2 and growth['solve']['bytes_per_size'] == 100, growth)
    few = tables.build(records.Times(times.path, times.sessions, times.runs[:4]))
    checks.add('no_exponent_from_few_sizes', all(entry['exponent'] is None for entry in few['tables']['scaling']['rows']))
    price = row('price_kinds', price='Spmv')
    checks.add('price_ratio', math.isclose(price.get('ratio') or 0.0, 3.0, rel_tol=1e-3)
               and price['farthest_run'] == 'slow.json/run' and price['band_when_corrected'] < 2.5, price)
    findings = {(entry['run'], entry['finding']) for entry in entries['iterations']['rows']}
    checks.add('iterations', ('many/run', 'iterations per solve') in findings and
               not any(run != 'many/run' for run, finding in findings if finding == 'iterations per solve'), sorted(findings))
    commands = report['commands'][:2]
    checks.add('commands', [command['run'] for command in commands] == ['slow.json/run', 'many/run']
               and all(f'--step {_STEP}' in command['command'] for command in commands)
               and commands[0]['get_model'] is None and 'selftest many --out' in commands[1]['get_model'], commands)
    only = tables.build(times, only='example')['overview']
    checks.add('one_group', only['runs'] == 1 and list(only['groups']) == ['example'], only)
    paths = output.write(folder, report, times)
    json.loads(paths[0].read_text(encoding='utf-8'), parse_constant=lambda name: 1 / 0)
    header, *lines = paths[1].read_text(encoding='utf-8').splitlines()
    checks.add('files', header.startswith('run,group,') and len({line.split(',')[0] for line in lines}) == 9
               and 'Largest steps' in paths[2].read_text(encoding='utf-8') and 'slow.json/run' in output.text(report))


def _check_history(checks, folder):
    from ..times_report import records, tables
    checks.add('no_file', _raises(FileNotFoundError, lambda: records.read(folder)))
    names = [f'case_{index}' for index in range(6)]
    size = 100_000
    _write_session(folder, [(name, _summary(size)) for name in names])
    said = _write_session(folder, [(name, _summary(size, factor=4.0 if name == 'case_3' else 1.05)) for name in names[:5]],
                          reused=('case_5', 'never_timed'))
    times = records.read(folder)
    changes = tables.build(times)['tables']['changes']
    found = {(row['run'], row['step'], row['verdict']) for row in changes['rows']}
    checks.add('slower_since', found == {('case_3/run', _STEP, 'slower'), ('case_3/run', 'whole run', 'slower')}
               and changes['compared_runs'] == 5 and changes['only_now'] == 1 and not changes['differences'], changes)
    checks.add('reused_without_times', len(said) == 1 and said[0].startswith('1 tests') and times.reused[0] == 'case_5', said)
    other = copy.deepcopy(times)
    for session in other.sessions.values():
        session['machine']['cpu'] = 'another'
    differences = tables.build(times, against=other)['tables']['changes']['differences']
    checks.add('other_machine_said', len(differences) == 1 and differences[0].startswith('Other processor'), differences)
    for _index in range(records.HISTORY):
        _write_session(folder, [('case_0', _summary(size))])
    with open(folder / records.FILE_NAME, 'a', encoding='ascii') as handle:
        handle.write('{"kind":"run","sess')
    times = records.read(folder)
    kept = [line['key'] for line in times.runs]
    checks.add('history', kept.count('selftest/case_0/run') == records.HISTORY and kept.count('selftest/case_5/run') == 1
               and 'cannot be read' in times.notes[0], kept)


def _check_run_history(checks, folder):
    """The run history: one model at known times, with solvers, on another machine and from two threads at once."""
    from ..io.model_io import save_model
    from ..times_report import history, history_output, history_store as store
    from ..times_report.records import run_record
    from .selftest_cache import QUICK_TRACE
    from .spec import DomainSpec, ModelSpec, PhysicsSpec, SolverSpec
    file = folder / 'slab.json'
    spec = ModelSpec(domain=DomainSpec(size_x=1.0, size_y=1.0), physics=[PhysicsSpec('heat', 'heat')])
    save_model(spec, file)
    solved = copy.deepcopy(spec)
    solved.solvers.append(SolverSpec('own', 'pcg', {'preconditioner': 'jacobi'}))
    solved.physics[0].solvers['linear'] = 'own'
    larger = copy.deepcopy(spec)
    larger.domain.size_x = 2.0
    record = run_record(_summary(100), {'heat': 'heat'})

    def add(model, seconds, machine='this', warm=False, status=store.COMPLETED):
        return store.add_record(store.origin(model, file, even_paused=True), {**record, 'wall_seconds': seconds + 2.0},
                                status, 'run', {'cpu': machine, 'gpu': None, 'threads': 1}, process='one', warm=warm)

    def newest(**scope):
        return history.query(**(scope or {'model': str(file)}))['models'][0]['series'][0]
    with mock.patch.dict(os.environ, {store.VARIABLE: str(folder / 'history.sqlite')}):
        checks.add('history_digests', store.problem_digest(solved) == store.problem_digest(spec) != store.problem_digest(larger)
                   and store.choice_of(solved)[1] == 'heat linear: pcg jacobi')
        checks.add('history_alone', add(spec, 10.0) == 1 and newest()['against_previous']['verdict'] == history.NO_EARLIER)
        for seconds in (10.1, 9.9, 10.0, 10.1, 9.9, 10.0, 10.1):
            add(spec, seconds)
        add(solved, 5.0)
        add(spec, 1000.0, machine='other')
        last = add(spec, 20.0)
        found = newest()
        checks.add('history_series', [found[name]['seconds'] for name in history.SERIES_RUNS] == [10.0, 10.1, 20.0]
                   and found['against_previous']['verdict'] == history.SLOWER and 'repeats of this run' in found['noise_from']
                   and [series['solver'] for series in history.query()['models'][0]['series']]
                   == ['Automatic', 'heat linear: pcg jacobi'], found)
        checks.add('history_bounded', len(store.rows()) == 1 + store.NEWEST + 1, len(store.rows()))   # first, newest, solver
        store.declare_first(last)
        add(spec, 10.0, warm=True)
        checks.add('history_not_comparable', newest()['first']['id'] == last
                   and newest()['against_previous']['verdict'] == history.NOT_COMPARABLE)
        store.add_stopped(store.origin(spec, file, even_paused=True), 'timeout', 60.0, 'cpu', {'heat': 'heat'}, 'run')
        checks.add('history_stopped', newest(module='heat')['against_previous']['verdict'] == history.NOT_COMPLETED)
        checks.add('history_print', 'timeout after 60 s' in history_output.text(history.query())
                   and str(folder) not in json.dumps(history.shared(history.query())))
        add(larger, 40.0)
        entry = history.query(model=str(file))['models']
        checks.add('history_other_problem', [item['as_file'] for item in entry] == [True, False]
                   and entry[1]['series'][0]['against_previous']['verdict'] == history.NO_EARLIER)
        before = len(store.rows("status = 'cancelled'"))
        threads = [threading.Thread(target=add, args=(spec, 1.0), kwargs={'status': 'cancelled'}) for _index in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        checks.add('history_at_once', before == 0 and len(store.rows("status = 'cancelled'")) == 2)
    slower = copy.deepcopy(record)
    for step in slower['steps'].values():
        next(iter(step['phases'].values()))['seconds'] += 1.0
    with mock.patch.dict(os.environ, {store.VARIABLE: str(folder / 'selftest.sqlite')}):
        found = []
        for via, times, trace in (('run', record, None), ('selftest', slower, QUICK_TRACE), ('selftest', record, 'sys.settrace')):
            store.add_record(store.origin(spec, file, even_paused=True), times, store.COMPLETED, via, {'cpu': 'this'},
                             {'call_trace': trace}, process='one', warm=True)
            found.append(newest()['against_previous'])
        checks.add('history_selftest_solvers', [entry['verdict'] for entry in found[1:]] == 2 * [history.NOT_COMPARABLE]
                   and [step['step'] for step in found[1]['steps']] == [_STEP] and found[2]['steps'] == []
                   and [entry['what'] for entry in found[2]['differs'] if entry['blocks']] == ['trace'], found)
    with mock.patch.dict(os.environ, {store.VARIABLE: 'off'}):
        checks.add('history_off', add(spec, 1.0) is None and history.query()['models'] == [])


def _raises(kind, function) -> bool:
    try:
        function()
    except kind:
        return True
    return False


def _check_performance_page(checks, folder):
    """The Performance page of the browser: one model twice as slow and one on another machine, through its routes."""
    import os
    import threading
    from types import SimpleNamespace
    from unittest import mock
    from ..app_state import run_history_view as view
    from ..io.model_io import save_model
    from ..times_report import history, history_store as store
    from ..times_report.records import run_record
    from ..web import performance_api
    from .spec import DomainSpec, ModelSpec, PhysicsSpec
    record, routes = run_record(_summary(100), {'heat': 'heat'}), {}
    app = SimpleNamespace(static_scripts=[], doc_lock=threading.Lock(), document=SimpleNamespace(history_file=None),
                          route=lambda method, path, handler, exact: routes.__setitem__(path, handler))
    performance_api.register(app)

    def get(**choices):
        return routes['/api/performance'](app, SimpleNamespace(query=choices))
    with mock.patch.dict(os.environ, {store.VARIABLE: str(folder / 'history.sqlite')}):
        checks.add('page_empty', view.EMPTY_TITLE in get()['html'])
        for name, seconds, machine in (('slab', 20.0, 'this'), ('rod', 1000.0, 'other')):
            file = folder / f'{name}.json'
            spec = ModelSpec(title=f'<b>{name}', domain=DomainSpec(size_x=1.0, size_y=1.0), physics=[PhysicsSpec('heat', 'heat')])
            save_model(spec, file)
            for wall, cpu in ((10.0, 'this'), (seconds, machine)):
                store.add_record(store.origin(spec, file, even_paused=True), {**record, 'wall_seconds': wall + 2.0},
                                 store.COMPLETED, 'run', {'cpu': cpu, 'gpu': None, 'threads': 1}, process='one', warm=True)
        app.document.history_file = str(folder / 'slab.json')
        page = get()
        checks.add('page_model', page['scope'] == view.MODEL and page['model']['open'] and '×2.00' in page['html']
                   and '<b>' not in page['html'].split('</h3>')[0] and 'data-box="' in page['chart'], page['html'])
        row, = view.modules_of(history.query()['models'], view.Choice())
        checks.add('page_sums', row['sum'] == (1, 10.0, 20.0) and row['counts'][view.NOT_COMPARABLE] == 1, row['sum'])
        parts = view.sections(view.items_of(history.query(module='heat')['models'], view.Choice()), view.Choice())
        checks.add('page_apart', [len(items) for _heading, items in parts] == [1, 1] and parts[1][0] is not None)
        checks.add('page_choice', _raises(ValueError, lambda: get(scope='all', order='colour')))
        for name in ('all.svg', 'all.csv', 'all.json', 'model.svg', 'model.csv'):
            choices = {'scope': 'all', 'listed': '1'} if name.startswith('all') else {'scope': 'model', 'name': page['name']}
            path = folder / name
            routes['/api/performance/save'](app, SimpleNamespace(json={'path': str(path), 'choices': choices}))
            text = path.read_text(encoding='utf-8')
            checks.add(f'page_saved_{name}', 'slab' in text and str(folder) not in text)
    checks.add('page_verdicts', set(view.VERDICTS) == set(history.VERDICTS))


def _check_times_report(_results):
    checks = SubChecks()
    _check_record(checks)
    for check in (_check_tables, _check_history, _check_run_history):
        with tempfile.TemporaryDirectory() as folder:
            check(checks, Path(folder))
    with tempfile.TemporaryDirectory() as folder:
        _check_performance_page(checks, Path(folder))
    return checks.result()


TIMES_REPORT_SELFTEST_CASES = (
    SelfTestCase(
        name='times_report',
        label='Times of many runs',
        description='CPU, no model run: made-up runs with known times go through the times file of a self-test and the '
                    'tables of the command times: the seconds add up, a solve six times too slow is found with what it '
                    'costs, exponents 1 and 1.5 are read back (none from four sizes), prices three times too low, '
                    'unusual iterations, changes against the run before and on another machine, the history kept and a '
                    'line cut off. The run history: another solver is the same problem and another size is not, first, '
                    'previous and current run, a change beyond the scatter, nothing said across machines, only the solvers '
                    'of a self-test against those of a plain run, stopped runs, '
                    'two writers at once. error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_times_report,
        backends=('cpu',)),
)
