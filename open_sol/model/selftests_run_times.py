"""CPU self-test of the run times (core.run_times): the clock on a made-up time, the record of a small run and of a
failed one, and the example records that the readers of a record are tested on (`example_runs`)."""
import json
import sys
import threading
import time
from dataclasses import replace

from .schema import SelfTestCase
from .selftest_helpers import SubChecks, no_runs

_BUILD_DIODE = (   # (step, phase, seconds) of a build
    ('model', 'validation + mesh / memory estimates', 0.0049), ('model', 'memory check + run-time estimate', 0.0026),
    ('mesh:mesh', 'domain', 0.0005), ('materials:mesh', 'materials', 0.0028),
    ('physics:semiconductor', "physics 'semiconductor'", 0.0031), ('physics:heat', "physics 'heat' finalize", 0.0043),
    ('couplings', "coupling 'dissipation'", 0.0002), ('couplings', 'runner prepare', 0.0002))
_BUILD_JOULE = (
    ('model', 'loading program parts', 0.1539), ('model', 'validation + mesh / memory estimates', 0.0077),
    ('model', 'memory check + run-time estimate', 0.0127), ('mesh:mesh', 'domain', 0.0009),
    ('materials:mesh', 'materials', 0.0039), ('physics:em', "physics 'em'", 0.0057),
    ('physics:em', "physics 'em' finalize", 0.0019), ('physics:heat', "physics 'heat' finalize", 0.0172),
    ('couplings', "coupling 'joule'", 0.0003), ('couplings', 'runner prepare', 0.0003))
_MACHINE = {'cpu': 'example processor', 'gpu': None, 'threads': 4, 'versions': {'numpy': '2.0.0', 'scipy': '1.14.0'}}
_MIB = 1 << 20
_WAIT = 1e-3   # s: a made-up wait for the device in the clock checks
_SPIN = range(200)


class _Clock:
    """Seconds that pass only when told."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def pass_time(self, seconds):
        self.now += seconds


def _play(times, clock, part, rows, not_covered=0.0):
    """Let the phases (step, phase, seconds[, calls[, span flags]]) and a remainder pass in `part`."""
    with times.part(part):
        clock.pass_time(not_covered)
        for step, phase, seconds, *more in rows:
            with times.span(step, phase, **(more[1] if len(more) > 1 else {})):
                clock.pass_time(seconds)
            times.count(step, phase, more[0] - 1 if more else 0)


def _record(build, study, build_rest=0.004, study_rest=0.003, output=0.0005, output_rest=0.0008, waits=False):
    from ..core import run_times
    clock = _Clock()
    with run_times.recording(synchronize=(lambda: None) if waits else None, clock=clock) as times:
        times.backend = 'gpu' if waits else 'cpu'
        times.machine = dict(_MACHINE, gpu='example card' if waits else None)
        times.memory = {'host': {'baseline_bytes': 180 * _MIB, 'peak_bytes': 260 * _MIB, 'method': 'reset'},
                        'steps': {step: {'device_peak_bytes': 40 * _MIB} for step, *_ in build[-1:] if waits}}
        _play(times, clock, 'build', build, build_rest)
        _play(times, clock, 'study', study, study_rest)
        _play(times, clock, 'output', (('output', 'derived values', output),), output_rest)
    return times.record()


def _summary(record, status='completed', message=''):
    """The entries of a run summary that go with the record."""
    parts, failed = record['parts'], status == 'failed'
    return {'status': status, 'message': message, 'wall_time': record['wall_seconds'] + 1e-4,
            'build_seconds_total': None if failed else parts['build']['seconds'],
            'study_seconds': None if failed else parts['study']['seconds'],
            'results_seconds': None if failed else 0.0, 'time_check': None, 'run_times': record}


def _sweep_record():
    from ..core import run_times
    clock = _Clock()
    with run_times.recording(clock=clock) as times:
        times.backend, times.machine = 'cpu', dict(_MACHINE)
        for index, (value, step, factorise, count) in enumerate((
                (0.5, 0.2282, 0.3372, 5), (1, 0.1840, 0.2966, 4), (2, 0.1856, 0.3035, 4), (4, 0.2514, 0.4610, 6),
                (8, 0.3385, 0.6750, 9), (16, 0.2444, 0.4422, 6), (32, 0.2427, 0.4666, 5))):
            with times.pass_(f'H_p = {value:g}', reused_build=index > 0):
                if index == 0:
                    _play(times, clock, 'build', (
                        ('model', 'validation + mesh / memory estimates', 0.0409),
                        ('mesh:triangles', 'element meshes for the memory check', 0.2485),
                        ('mesh:triangles', 'domain', 0.0190), ('materials:triangles', 'materials', 0.0021),
                        ('physics:magnetic', "physics 'magnetic'", 0.1710)), 0.0059)
                _play(times, clock, 'study', (('work:magnetic', 'step', step),
                                              ('solver:magnetic:linear', 'factorise', factorise, count),
                                              ('solver:magnetic:linear', 'solve', 0.0042 * count, count)), 0.024)
                _play(times, clock, 'output', (('output', 'derived values', 0.0010),
                                               ('output', 'feature results', 0.0019)), 0.001)
        clock.pass_time(0.09)
    return times.record()


def example_runs() -> dict:
    """{name: {'model': the example model it belongs to, 'summary': part of a run summary with 'run_times'}}: small
    records of every shape for the tests of their readers. The numbers of the cpu runs are near those of one real
    run each; those with backend 'gpu' ('split', 'loop') are invented."""
    from ..core.run_times import CLOCKS, check
    joule_study = (('solver:heat:linear', 'solve', 0.1239, 27), ('work:heat', 'step', 0.0154, 27),
                   ('couplings', 'thermo_optic', 0.0165, 27), ('couplings', 'joule', 0.0044, 26))
    factorise = ('solver:heat:linear', 'factorise', 0.1471)
    diode = (('work:semiconductor', 'step', 0.2271, 5), ('solver:semiconductor:linear', 'factorise', 0.6176, 59),
             ('solver:semiconductor:linear', 'solve', 0.1165, 90), ('solver:heat:linear', 'solve', 0.0021, 5),
             ('work:heat', 'step', 0.0006, 5), ('couplings', 'dissipation', 0.0120, 5),
             ('couplings', 'temperature', 0.0003, 5))
    stepping = (('work:em', 'step', 6.8582, 12848), *joule_study)
    slow, fast = {'sync': True}, {'queued': True}
    n_ticks = 12848
    diode_model, light_model = ('multiphysics/self_heating_diode',
                                'multiphysics/analytic_fdtd_lossy_slab_transient_heat')
    records = {
        'stationary': (diode_model, _record((*_BUILD_DIODE, ('solver:heat:linear', 'factorise', 0.0062)), diode,
                                            output=0.0126)),
        'eigen': ('em/analytic_conical_walled_guide', _record(
            (('model', 'validation + mesh / memory estimates', 0.0043), ('mesh:mesh', 'domain', 0.0006),
             ('materials:mesh', 'materials', 0.0010), ('physics:em', "physics 'em'", 0.0009)),
            (('solver:em:eigen', 'factorise', 0.2386), ('solver:em:eigen', 'solve', 0.7481, 57),
             ('solver:em:eigen', 'search', 0.4100), ('work:em', 'step', 0.4000)))),
        'time_dependent': (light_model, _record((*_BUILD_JOULE, factorise), stepping, study_rest=0.1720)),
        'sweep': ('magnetic/library_steel_toroid_saturation', _sweep_record()),
        'failed': (diode_model, _record(_BUILD_DIODE, diode[:3], study_rest=0.0010, output=0.0, output_rest=0.002)),
        'functions': (light_model, _record((*_BUILD_JOULE, factorise),
                                           (('work:em', 'step', 9.1111, 12848), *joule_study), study_rest=0.9571)),
        'split': (light_model, _record((*_BUILD_JOULE, factorise), (
            ('work:em', 'H update + PML', 1.90, n_ticks, slow), ('work:em', 'E update + PML', 2.10, n_ticks, slow),
            ('work:em', 'sources', 0.60, 25696, slow), ('work:em', 'monitors', 0.35, 12848, slow),
            ('work:em', 'step', 0.40, 12848, slow), *joule_study), study_rest=0.9, waits=True)),
        'loop': (light_model, _record((*_BUILD_JOULE, factorise), (
            ('loop:em+heat', 'step', 2.80, 12848, slow), ('work:heat', 'step', 0.09, 12848, fast),
            ('solver:heat:linear', 'solve', 0.31, 12848), ('couplings', 'joule', 0.02, 128, slow)), waits=True))}
    functions = records['functions'][1]
    functions['level'] = 'functions'
    solve = ['', "<method 'solve' of 'SuperLU' objects>", 27, 0.1238, 0.1238,
             [['solvers/sparse_direct.py:812', 'superlu_solve', 27, 0.1238]]]
    exact = {'cost_seconds': 0.0, 'mismatch_seconds': None, 'syncs': []}
    updates = [['physics/em/solvers/fdtd_ez_2d_kernels.py:133', '_update_h_host', 12848, 2.2595, 3.6814, []],
               ['physics/em/solvers/fdtd_ez_2d_kernels.py:257', '_update_e_host', 12848, 1.9918, 3.2698, []],
               ['physics/em/solvers/fdtd_ez_2d_kernels.py:63', 'host_cpml_step', 51392, 1.4463, 2.2119, []]]
    functions['functions'] = {
        'work:em': {**exact, 'seconds': 8.8246, 'cost_seconds': 0.2865, 'rows': updates},
        'solver:heat:linear': {**exact, 'seconds': 0.1309, 'mismatch_seconds': -0.0162, 'rows': [solve]},   # wrong
        'not covered': {**exact, 'seconds': 0.18,
                        'rows': [['', '<built-in method time.sleep>', 117, 0.0093, 0.0093, []]],
                        'syncs': [['core/backend.py:203', 'synchronize', 118, 0.0001, 0.0001, []]]},
        'whole run': {**exact, 'seconds': 9.2, 'cost_seconds': 0.3, 'rows': [*updates, solve]}}
    records['split'][1]['level'] = 'split'
    for _key, step in (*functions['steps'].items(), *records['split'][1]['steps'].items()):
        for phase in step['phases'].values():
            phase['cpu_seconds'] = 0.75 * phase['seconds']
    for phase in records['split'][1]['steps']['work:em']['phases'].values():
        phase['wait_seconds'] = 0.5 * phase['seconds']
    records['time_dependent'][1]['repeats'] = [
        {'cold': index == 0, 'wall_seconds': wall, 'steps': {'work:em': step, 'solver:heat:linear': 0.271}}
        for index, (wall, step) in enumerate(((7.551, 6.858), (7.402, 6.861), (7.318, 6.790)))]
    for _model, record in records.values():
        check(record)
    if {phase['clock'] for _model, record in records.values() for step in record['steps'].values()
            for phase in step['phases'].values()} != set(CLOCKS):
        raise ValueError('example records: every clock appears in one of them')
    failure = 'the drift-diffusion solve did not converge (example)'
    return {name: {'model': model, 'summary': _summary(record, *(('failed', failure) if name == 'failed' else ()))}
            for name, (model, record) in records.items()}


# ---- checks ----
def _check_clock(checks):
    from ..core import run_times
    clock, solve = _Clock(), run_times.solver_step('heat', 'linear')
    waits = []

    def synchronize():
        waits.append(clock.now)
        clock.pass_time(_WAIT)

    with run_times.recording(clock=clock) as times:
        with run_times.part('study'), run_times.pass_('P = 1'):
            clock.pass_time(1.0)
            with run_times.span('work:heat', 'step'):
                clock.pass_time(2.0)
                with run_times.span(solve, 'solve'):
                    clock.pass_time(4.0)
                clock.pass_time(8.0)
                run_times.book(solve, 'factorise', 3.0)
                run_times.count('work:heat', 'step', 9)
                checks.add_raises('book_more_than_spent', lambda: run_times.book(solve, 'factorise', 8.0))
        try:
            with run_times.part('build'), run_times.span('mesh:m', 'domain'):
                clock.pass_time(16.0)
                raise KeyError('a build that fails')
        except KeyError:
            pass
        clock.pass_time(32.0)
        seen = []
        thread = threading.Thread(target=lambda: seen.append(run_times.active()))
        thread.start()
        thread.join()
        checks.add_raises('unknown_step', lambda: run_times.span('heat', 'x').__enter__())
    record = times.record()
    run_times.check(record)
    steps = record['steps']
    checks.add('self_times', (steps['work:heat']['seconds'], steps[solve]['phases']['solve']['seconds'],
                              steps[solve]['phases']['factorise']['seconds'], steps['mesh:m']['seconds'],
                              record['not_covered_seconds'], record['wall_seconds'])
               == (7.0, 4.0, 3.0, 16.0, 33.0, 63.0),
               value=record['parts'])
    checks.add('calls_and_build_share', steps['work:heat']['phases']['step']['calls'] == 10
               and steps['mesh:m']['phases']['domain']['build_seconds'] == 16.0)
    checks.add('pass_steps', record['passes'] == [{'label': 'P = 1', 'runs': 1, 'seconds': 15.0, 'reused_build': False,
                                                   'steps': {'work:heat': 7.0, solve: 7.0}}], value=record['passes'])
    checks.add('other_thread_not_timed', seen == [None] and run_times.active() is None)
    with run_times.span('no key at all', 'x'):   # nothing records: nothing is checked either
        pass

    clocks = {}
    for level in ('basic', 'split'):
        waits.clear()
        with run_times.recording(level, synchronize, clock) as times:
            for phase, flags in (('host', {}), ('slow', {'sync': True}), ('fast', {'queued': True})):
                with times.span('work:em', phase, **flags):
                    clock.pass_time(1.0)
        phases = times.record()['steps']['work:em']['phases']
        if level == 'split':   # the wait at its start is time of what is around a span
            waited = [phase['wait_seconds'] for phase in phases.values()]
        clocks[level] = (len(waits), *((phases[name]['clock'], round(phases[name]['seconds'], 6)) for name in phases))
    slow = 2 if run_times.SYNC_SLOW_STEPS else 0
    checks.add('waits_by_level', clocks == {
        'basic': (slow, ('exact', 1.0), ('synced', 1.0 + _WAIT) if slow else ('queued', 1.0), ('queued', 1.0)),
        'split': (4, ('exact', 1.0), ('synced', 1.0 + _WAIT), ('synced', 1.0 + _WAIT))}, value=str(clocks))
    checks.add('wait_seconds', waited == [0.0, _WAIT, _WAIT], value=waited)

    with run_times.recording(clock=clock) as times:   # the limits of a record
        with run_times.pass_('outer'):
            for index in range(run_times.MAX_PASSES + 5):
                with run_times.pass_(index), run_times.span('work:em', f'phase {index % (run_times.MAX_PHASES + 8)}'):
                    clock.pass_time(1.0)
    record = times.record()
    run_times.check(record)
    checks.add('limits', len(record['passes']) == run_times.MAX_PASSES and record['passes'][-1]['runs'] == 6
               and record['passes'][0]['label'] == 'outer: 0'
               and len(record['steps']['work:em']['phases']) == run_times.MAX_PHASES
               and record['steps']['work:em']['seconds'] == run_times.MAX_PASSES + 5.0)
    record['steps']['work:em']['seconds'] += 1.0
    checks.add_raises('check_finds_a_wrong_sum', lambda: run_times.check(record))

    with run_times.recording('functions') as times:
        with run_times.span('work:em', 'step'):
            sorted(range(10))
        with run_times.span('work:heat', 'step'):
            json.dumps({})
    tables = times.record()['functions']
    names = {key: ' '.join(row[1] for row in table['rows']) for key, table in tables.items()}
    checks.add('function_tables', 'sorted' in names['work:em'] and 'dumps' in names['work:heat']
               and 'dumps' not in names['work:em'], value=names)


def _spin(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        sum(_SPIN)


def _check_function_tables(checks):
    """Calls and returns of other threads while a table is kept (cProfile booked them on the computing thread), a step
    inside an open function, and a table whose hook another program took out."""
    from ..core import run_times
    stop = threading.Event()

    def look():
        while not stop.wait(1e-4):
            sorted(_SPIN)
    threads = [threading.Thread(target=look) for _ in range(2)]
    with run_times.recording('functions') as times:
        for thread in threads:
            thread.start()
        with run_times.span('work:em', 'step'):
            _spin(0.02)
            with run_times.span('work:heat', 'step'):
                _spin(0.01)
            _spin(0.02)
        stop.set()
        for thread in threads:
            thread.join()
    record = times.record()
    run_times.check(record)
    tables = record['functions']
    rows = {(key, row[1]): row for key, table in tables.items() for row in table['rows']}
    total, spin = 'whole run', '<built-in method builtins.sum>'
    checks.add('other_threads_not_in_the_table', ('work:em', '<built-in method builtins.sorted>') not in rows
               and all(table['mismatch_seconds'] is None for table in tables.values())
               and 0.04 <= rows['work:em', '_spin'][4] <= 1.01 * record['steps']['work:em']['seconds']
               and rows[total, '_spin'][2] == 3 and rows['work:em', '_spin'][2] == 2,
               value={key: {**table, 'rows': table['rows'][:4]} for key, table in tables.items()})
    checks.add_relative('rows_and_cost_are_the_clock', tables[total]['seconds'] + tables[total]['cost_seconds'],
                        record['wall_seconds'], 1e-3)
    callers = rows[total, spin][5]
    checks.add('callers', callers[0][1] == '_spin' and callers[0][2] == rows[total, spin][2]
               and rows['work:em', '_spin'][5] == [], value=callers)
    checks.add('processor_time', all(phase['cpu_seconds'] is not None and phase['wait_seconds'] is None
                                     for step in record['steps'].values() for phase in step['phases'].values()))
    with run_times.recording('functions') as times, run_times.span('work:em', 'step'):
        sys.setprofile(None)
        _spin(0.005)
    lost = times.record()['functions']['work:em']['mismatch_seconds']
    checks.add('a_wrong_table_says_so', lost is not None and lost < -0.004, value=lost)


def _check_dependency_trace(checks):
    """The trace behind the reuse of passed tests (selftest_cache): every trace is told of code that an earlier one saw,
    of code in threads and under a function table, and frees its tool id. Python 3.12+: before, or in a debugger, the
    running self-test holds the one tracer there is."""
    from ..core import run_times
    from . import selftest_cache
    if selftest_cache.call_trace() != selftest_cache.QUICK_TRACE:
        return
    own_id = 3   # the running self-test has the other one

    def traced(start):
        stop = start()
        try:
            with run_times.recording('functions'), run_times.span('work:em', 'step'):
                _spin(0.0)
            thread = threading.Thread(target=_Clock().pass_time, args=(1.0,))
            thread.start()
            thread.join()
        finally:
            codes = stop()
        return selftest_cache.code_units(codes), {code.co_qualname for code, _module in codes}
    every_call, _names = traced(selftest_cache._trace_codes)
    for name in ('first', 'again'):
        units, names = traced(lambda: selftest_cache._monitor_codes(own_id))
        checks.add(f'trace_{name}', every_call <= units and {'_spin', '_Clock.pass_time'} <= names
                   and sys.monitoring.get_tool(own_id) is None, sorted(every_call - units))


def _check_solver_spans(checks):
    """Direct solver: factorisations and solves (a block of 3 counts 3) under its box, equal results."""
    import numpy as np
    import scipy.sparse

    from ..core import run_times
    from ..core.step_graphs import StepGraphCache
    from ..solvers.sparse_direct import SparseDirectSolver
    from ..solvers.timed_direct import TimedDirectSolver
    step = run_times.solver_step('heat', 'linear')
    matrix = scipy.sparse.diags([-1.0, 4.0, -1.5], [-1, 0, 1], shape=(30, 30), format='csr')
    block = np.random.default_rng(0).random((30, 3))
    timed = TimedDirectSolver(back_end='scipy_splu', backend='cpu')
    timed.flow_step = step
    plain = SparseDirectSolver(back_end='scipy_splu', backend='cpu').factorize_host(matrix, real=True)
    with run_times.recording('functions') as times:
        factor = timed.factorize_host(matrix, real=True)
        solutions = factor.solve_host(block[:, 0]), factor.solve_host_block(block)
        timed.factorize_host(matrix, real=True).solve_host(block[:, 1])   # the factor lives in this line only
    record = times.record()
    phases = record['steps'][step]['phases']
    checks.add('direct_solver_calls', {name: phase['calls'] for name, phase in phases.items()}
               == {'factorise': 2, 'solve': 5}, value=str(phases))
    checks.add('direct_solver_equal', np.array_equal(solutions[0], plain.solve_host(block[:, 0]))
               and np.array_equal(solutions[1], plain.solve_host_block(block)))
    checks.add('direct_solver_functions', any('splu' in row[1] or 'SuperLU' in row[1]
                                              for row in record['functions'][step]['rows']),
               value=[row[1] for row in record['functions'][step]['rows']][:12])
    parts = {}
    for level in ('basic', 'split'):
        with run_times.recording(level) as times, run_times.span('work:em', 'step'), run_times.step_part('walls'):
            pass
        parts[level] = sorted(times.record()['steps']['work:em']['phases'])
    checks.add('step_parts_at_split_only', parts == {'basic': ['step'], 'split': ['step', 'walls']}, value=str(parts))
    from ..solvers.pcg import PCGSolver
    found = {}
    for level in run_times.LEVELS:   # a preconditioner timed apart at 'split', the same solution everywhere
        solver, solution = PCGSolver(tolerance=1e-10, backend='cpu'), np.zeros(30)
        solver.flow_step = step
        laplacian = scipy.sparse.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(30, 30), format='csr')
        solver.factorize(laplacian, lambda residual, out: np.multiply(residual, 0.25, out=out))
        with run_times.recording(level) as times:
            solver.solve(block[:, 0], solution)
        phases = times.record()['steps'][step]['phases']
        found[level] = (sorted(phases), solution.tobytes())
    checks.add('preconditioner_apart_at_split_only', [found[level][0] for level in run_times.LEVELS] == [
        ['solve'], ['preconditioner', 'solve'], ['solve']] and len({entry[1] for entry in found.values()}) == 1,
        value=[entry[0] for entry in found.values()])
    checks.add('no_graphs_on_the_cpu', not StepGraphCache(np, 1, 'test').enabled)


def _check_runs(checks):
    """A small real run and one whose build fails."""
    from ..core import run_times
    from .study import RunControl, StudyFailed, StudyFinished, release_session, run_study
    from ..physics.heat.selftests import heated_slab_spec
    spec = heated_slab_spec()
    spec.solver_defaults.backend = 'cpu'
    events = []
    release_session(None, run_study(spec, events.append, RunControl(live_results=False, keep_solutions=False,
                                                                       timing_runs=2)))
    summary = events[-1].summary if isinstance(events[-1], StudyFinished) else {}
    record = summary.get('run_times')
    run_times.check(record)
    json.dumps(record, allow_nan=False)
    build = record['parts']['build']
    checks.add_bound('wall_time', abs(summary['wall_time'] - record['wall_seconds']), 0.05)
    checks.add_bound('build_covered', build['not_covered_seconds'] / build['seconds'], 0.5)
    checks.add('timed_twice', [entry['cold'] for entry in record['repeats']] == [True, False]
               and record['repeats'][1]['wall_seconds'] == record['wall_seconds'], value=record['repeats'])
    host = record['memory']['host']
    checks.add('memory_and_machine', record['machine']['threads'] >= 1 and 'scipy' in record['machine']['versions']
               and (host['peak_bytes'] is None or host['peak_bytes'] >= host['baseline_bytes'] > 0),
               value=record['memory'])
    checks.add('nothing_unplaced', run_times.UNPLACED_STEP not in record['steps'], value=sorted(record['steps']))

    def failing_build(*_arguments, **_options):
        raise ValueError('made-up build failure')

    events.clear()
    run_study(spec, events.append, RunControl(live_results=False), build=failing_build)
    failed = events[-1]
    checks.add('failed_run_keeps_its_times', isinstance(failed, StudyFailed) and failed.run_times is not None
               and 'build' in failed.run_times['parts'])
    run_times.check(failed.run_times)


def _check_examples(checks):
    """The example records pass run_times.check (example_runs) and their steps are boxes of the solve flow."""
    from ..core import run_times
    from ..app_state.document import ModelDocument
    from ..app_state.flow_view import LINK_LABEL_LINE, document_flow, flow_layout
    from ..io.model_io import load_model
    from .builder import build_steps
    from .describe_goals import EXAMPLES_DIR
    from .schema import get_registry
    flows, documents = {}, {}
    for name, example in example_runs().items():
        model, record = example['model'], example['summary']['run_times']
        json.dumps(example, allow_nan=False)
        if model not in flows:
            spec = load_model(EXAMPLES_DIR / f'{model}.json')
            spec.solver_defaults.backend = 'cpu'
            documents[model] = ModelDocument(get_registry(), spec)
            flows[model] = {step.key for step in document_flow(documents[model]).steps}
            checks.add(f'build_steps_{model}', build_steps(spec) <= flows[model])
        unknown = {key for key in record['steps'] if not key.startswith('loop:')} - flows[model]
        checks.add(f'steps_{name}', not unknown, value=sorted(unknown))
        flow = document_flow(documents[model], None, example['summary'])
        _check_flow_times(checks, name, flow, record)
        layout = flow_layout(flow, documents[model].spec)
        names = [(curve.label_anchor[0], curve.label_anchor[1]) for curve in layout.links]
        checks.add(f'link_names_{name}', len(names) == len(flow.links) and all(
            abs(a[1] - b[1]) >= LINK_LABEL_LINE for index, a in enumerate(names) for b in names[:index]
            if abs(a[0] - b[0]) < 1.0) and not any(
            box.rect.y < y + LINK_LABEL_LINE and y < box.rect.bottom and box.rect.x < x < box.rect.right
            for x, y in names for box in layout.boxes), value=names)
    checks.add('step_keys', run_times.is_step_key('solver:a:b') and not run_times.is_step_key('solver:a')
               and not run_times.is_step_key('mesh:'))


def _check_flow_times(checks, name, flow, record):
    """The boxes, the loops stepped together and the time in no box add up to the wall time, in the saved file too; the
    page has the main tables and escapes what a run said."""
    from ..app_state.flow_story import story
    from ..app_state.flow_view import box_lines, overview_html, step_html
    from .flow_times import WHOLE_BOX, times_file
    wall = record['wall_seconds']
    boxes = sum(step.measured_seconds or 0.0 for step in flow.steps)
    shared = sum(loop.seconds for loop in flow.run.shared)
    checks.add_bound(f'flow_sum_{name}', abs(boxes + shared + record['not_covered_seconds'] - wall) / wall, 1e-6)
    saved = json.loads(times_file(flow, '.json'))['rows']
    whole = sum(row['seconds'] or 0.0 for row in saved if row['phase'] == WHOLE_BOX or row['box'].startswith('loop:'))
    checks.add_bound(f'saved_sum_{name}', abs(whole - wall) / wall, 1e-6)
    checks.add(f'csv_{name}', times_file(flow, '.csv').count('\n') == len(saved) + 1)
    page = overview_html(flow, '') + story(flow, '')['summary']
    details = ''.join(step_html(flow, step) for step in flow.steps)
    checks.add(f'page_{name}', 'Where the time went' in page and 'Measured time' in details
               and all(box_lines(flow, step)[1] for step in flow.steps)
               and ('This run failed' in page) == (name == 'failed')
               and ('Functions of this box' in details) == ('Functions of the whole run' in page)
               == ('This table is wrong' in details) == ('called by <code>superlu_solve' in details)
               == (record['level'] == 'functions')
               and ('Processor time' in details) == (record['level'] != 'basic')
               and ('waiting for the graphics card</span>' in details) == (record['level'] == 'split')
               and ('stepped together' in details) == bool(flow.run.shared))
    if name == 'failed':
        run = replace(flow.run, message='<b>&')
        checks.add('flow_escapes', '<b>&' not in overview_html(replace(flow, run=run), ''))


def _check_run_times(_results_by_name):
    checks = SubChecks()
    _check_clock(checks)
    _check_function_tables(checks)
    _check_dependency_trace(checks)
    _check_solver_spans(checks)
    _check_examples(checks)
    _check_runs(checks)
    return checks.result()


RUN_TIMES_SELFTEST_CASES = (
    SelfTestCase(
        name='run_times',
        label='Run times: where the time of a run went',
        description='CPU, inside the check: spans, booked seconds, passes and parts on a made-up clock add up to the '
                    'wall time, also when a build fails, a thread without a clock is not timed, waits for the device '
                    'follow the level, and the limits of the record hold; function tables add up to the clock while other '
                    'threads work, and say so when they do not; the trace behind the reuse of passed tests is '
                    'told of the same code every time, in threads too; made-up example records of every kind of run '
                     'fit the boxes of the solve flow of an example model, whose times add up to the wall time on the '
                     'page and in the saved file; a heated slab (run twice) records its build by box, its memory '
                     'and the computer, a direct solver its work, and '
                    'a failed build still says where the time went. error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_run_times,
        backends=('cpu',),
        max_wall_time=30.0),
)
