"""CPU self-tests of run progress across a pause: study.run_clock leaves out the time a thread waits paused in
RunControl.checkpoint (also when cancelled while paused), a paused transient run's Progress wall times and rates
count running time only while summary wall_time stays the wall clock, and app_state.run_status takes the paused
time off a sweep's time remaining; registered by study.register. Warnings of
computed results reach the run log once (study.tell_result_warnings), what a run that ended early or a study without
some result gives to the readers of api.Results, the lines of a long build, the texts of events and failures, a build's memory warning
knows the host items of the cpu backend, and a derived series is quiet about values that come with the first step."""
import threading
import time

from .schema import TIME_DEPENDENT_STUDY, SelfTestCase
from .selftest_helpers import SubChecks, cpu_defaults, no_runs
from .spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                   StudySpec)

_PAUSE_SECONDS = 0.2   # twice the 0.1 s bound of the run clock


def _clock_checks(add):
    """run_clock across a paused checkpoint (resumed, then cancelled) in a worker thread."""
    from .study import Cancelled, RunControl, paused_seconds, run_clock
    record = {}

    def worker(control, key):
        start_wall, start_run, start_paused = time.perf_counter(), run_clock(), paused_seconds()
        try:
            control.checkpoint()
            record[key + '_outcome'] = 'resumed'
        except Cancelled:
            record[key + '_outcome'] = 'cancelled'
        record[key] = (time.perf_counter() - start_wall, run_clock() - start_run, paused_seconds() - start_paused)

    for key, release in (('resume', 'resume'), ('cancel', 'cancel')):
        control = RunControl(live_results=False)
        control.pause()
        thread = threading.Thread(target=worker, args=(control, key))
        thread.start()
        time.sleep(_PAUSE_SECONDS)
        getattr(control, release)()
        thread.join(10.0)
        wall, run, paused = record.get(key, (0.0, 1.0, 0.0))
        add(f'run_clock_{key}', record.get(key + '_outcome') == ('resumed' if key == 'resume' else 'cancelled')
            and wall >= _PAUSE_SECONDS and run < 0.1 and abs(wall - run - paused) < 1e-3,
            {'wall': wall, 'run_clock': run, 'paused': paused})
    unpaused = RunControl(live_results=False)
    before = paused_seconds()
    unpaused.checkpoint()
    add('unpaused_checkpoint_free', paused_seconds() == before)


def _run_checks(add):
    """Heat in time in a small block on the CPU, paused for _PAUSE_SECONDS after its first stepping Progress."""
    from .study import Progress, RunControl, StudyFailed, StudyFinished, release_session, run_study
    spec = ModelSpec(
        title='Self-test: progress across a pause', domain=DomainSpec(size_x=2e-3, size_y=1e-3),
        geometry=[GeometrySpec('probe_point', 'point', {'x': 1e-3, 'y': 0.9e-3})],
        materials=[MaterialSpec('silicon', library='silicon', selection=['all'])],
        physics=[PhysicsSpec('heat', 'heat', settings={'time_mode': 'transient', 'time_step': 1e-4}, features=[
            FeatureSpec('source', 'heat_source', ['all'], {'Q': 1e9}),
            FeatureSpec('heat_sink', 'temperature', ['y_lo'], {'temperature': 293.15}),
            FeatureSpec('probe', 'temperature_probe', ['probe_point'])])],
        meshes=[MeshSpec(mode='uniform', dx=20e-6)], solver_defaults=cpu_defaults(),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 0.05, 'output_interval': 0.01}))
    control = RunControl(live_results=False)
    events, paused = [], []

    def emit(event):
        events.append(event)
        if isinstance(event, Progress) and event.tick > 0 and not paused:
            paused.append(time.perf_counter())
            control.pause()
            threading.Timer(_PAUSE_SECONDS, control.resume).start()

    session = run_study(spec, emit, control)
    try:
        failed = [event.message for event in events if isinstance(event, StudyFailed)]
        if failed:
            raise RuntimeError(f'study failed: {failed[-1]}')
        summary = [event.summary for event in events if isinstance(event, StudyFinished)][-1]
        last = [event for event in events if isinstance(event, Progress)][-1]
        wall_time = float(summary['wall_time'])
        rate = last.tick / last.wall_elapsed if last.wall_elapsed > 0.0 else 0.0
        add('progress_excludes_pause', bool(paused) and wall_time - last.wall_elapsed >= _PAUSE_SECONDS
            and last.wall_elapsed > 0.0,
            {'summary_wall_time': wall_time, 'progress_wall_elapsed': last.wall_elapsed})
        add('rate_on_running_time', abs(last.ticks_per_second - rate) <= 0.05 * rate + 1e-9 or last.tick == 0,
            {'ticks_per_second': last.ticks_per_second, 'ticks / wall_elapsed': rate})
        _late_warning_checks(add, session, events)
    finally:
        release_session(None, session)


def _late_warning_checks(add, session, events):
    """Warnings given while the results of the finished run are fetched: in its log, once."""
    from .result_views import fetch_feature_results
    from .study import LogEvent
    name, solver = next(iter(session.physics.items()))
    physics, feature, _ = session.summary().feature_results[0]
    plain = session.feature_result(physics, feature)
    solver.runtime_warnings.append('a late solver warning')
    session.feature_result = lambda *key: {**plain, 'warnings': ['a doubt']}
    for _ in range(2):
        fetch_feature_results(session, [(physics, feature)])
    expected = [f"physics '{name}': a late solver warning", f'{physics}.{feature}: a doubt']
    told = [event.message for event in events if isinstance(event, LogEvent) and event.message in expected]
    add('told_after_the_run', told == expected, told)


def _status_checks(add):
    """RunStatus on a fake clock: a sweep's time remaining uses the clock time since start_job minus the paused time."""
    from types import SimpleNamespace

    from ..app_state.run_status import RunStatus, eta_text
    from .study import SweepStep
    now = [0.0]
    status = RunStatus(clock=lambda: now[0])
    status.start_job('run', 'Running')
    status.sweep_step(SweepStep(0, 2, 'p', 1.0))
    now[0] = 10.0
    status.paused_changed(True, True)
    now[0] = 70.0
    status.paused_changed(False, True)
    now[0] = 80.0
    progress = SimpleNamespace(fraction=0.5, t=0.0, t_end=0.0, tick=5, wall_elapsed=20.0, ticks_per_second=0.25,
                               message='', tick_unit='step', stages=(), stage_index=0, stage_fraction=None,
                               stage_elapsed=None, at_once=0)
    status.progress(progress, False)   # 20 s running: 10 before the pause, 10 after it
    shown = [status.fields['eta']]
    now[0] = 90.0
    status.paused_changed(True, True)
    now[0] = 500.0
    status.progress(progress, True)    # still paused: 30 s running, the open pause left out too
    shown.append(status.fields['eta'])
    expected = [eta_text(0.25, 20.0), eta_text(0.25, 30.0)]
    add('sweep_eta_excludes_pause', shown == expected, {'eta': shown, 'expected': expected})


def _build_line_checks(add):
    """BuildProgress on a fake clock: the lines of a step of 4 s, of one of 28 s that logs once, and of a quiet row of
    short steps."""
    from ..core.build_progress import BuildProgress, report
    now, lines = [0.0], []
    progress = BuildProgress(lambda level, message: lines.append((now[0], message)), clock=lambda: now[0])

    def wait(seconds):
        for _ in range(seconds):
            now[0] += 1.0
            progress.look()
    progress.begin('short')
    wait(4)
    progress.begin('long')
    wait(12)
    progress.log('info', 'a word')
    progress.report(0.4)
    wait(16)
    progress.begin(None)
    for step in range(3):
        progress.begin(f'step {step}')
        wait(4)
    report(0.5)   # outside a build: nothing
    add('build_lines', lines == [
        (9.0, 'Building: long, 5 s so far'), (16.0, 'a word'), (26.0, 'Building: long, 40 %, 22 s so far'),
        (32.0, 'Building: long done in 28 s'), (42.0, 'Building: step 2, 2 s so far')], lines)


def _time_left_checks(add):
    """api.time_left on made-up clocks: a line once the frequencies go on at one pace, the second at half the rest, the
    sweep's values before the frequencies inside them; growing costs, pieces that are not counted and a peak search
    give no time."""
    from ..api.time_left import TimeLeft
    from .study import Progress, SweepStep

    def told(durations, event):
        now = [0.0]
        time_left, lines = TimeLeft(clock=lambda: now[0]), []
        for done, seconds in enumerate([*durations, 0.0]):
            lines.append(time_left(event(done, len(durations), now[0])))
            now[0] += seconds
        return [line.strip() for line in lines if line is not None]

    def frequency(done, total, now):
        return Progress(done / total, 0.0, 0.0, done, now, 1.0, counted=(done, total, 'frequencies'))
    even = [18.0] + [12.0] * 20
    found = {
        'frequencies': told(even, frequency), 'growing': told([3.0 * n for n in range(1, 21)], frequency),
        'not_counted': told(even, lambda done, total, now: Progress(done / total, 0.0, 0.0, done, now, 1.0)),
        'sweep': told([100.0, 90.0, 90.0], lambda done, total, now: SweepStep(min(done, 2), total, 'P', 1.0)),
        'peak_search': told(even, lambda done, total, now: SweepStep(done, total, 'P', 1.0, searching=True))}
    add('time_left', found == {
        'frequencies': ['about 4 min left (measured from the first 2 of 21 frequencies)',
                        'about 2 min left (measured from the first 12 of 21 frequencies)',
                        'about 50 s left (measured from the first 17 of 21 frequencies)',
                        'about 20 s left (measured from the first 19 of 21 frequencies)'],
        'growing': ['no time left is told: the frequencies take longer and longer (4 of 20 done, the last in 12 s)'],
        'not_counted': [], 'sweep': [
            'about 3 min left (measured from the first 1 of 3 values of the sweep)',
            'about 2 min left (measured from the first 2 of 3 values of the sweep)'],
        'peak_search': []}, found)


def _check_progress_pause(_results_by_name):
    """Failed sub-checks (error = their count, tolerance 0)."""
    checks = SubChecks()
    _build_line_checks(checks.add)
    _clock_checks(checks.add)
    _status_checks(checks.add)
    _time_left_checks(checks.add)
    _run_checks(checks.add)
    return checks.result()


def _run_text_checks(add):
    """str() of the study events, the errors of a run told once each, and results without numpy scalars."""
    import json

    import numpy as np

    from .result_views import plain_scalars, rate_text
    from .study import BuildFailed, Progress, SweepStep, distinct_errors, lost_run_text
    lines = [str(Progress(0.42, 0.0, 0.0, 3, 1.0, 2.0, 'Solving', stages=('a', 'b'), stage_index=1,
                          stage_fraction=0.5)), str(SweepStep(0, 3, 'P', 2.0)), str(BuildFailed('no mesh', 'long', []))]
    add('event_lines', lines == ['   42% [stage 2/2 b 50%] Solving', 'sweep 1/3: P = 2',
                                 '[error] build failed: no mesh'],
        lines)
    rates = [rate_text(rate, 'step') for rate in (1234.0, 1.5, 0.4, 0.004, 0.0)]
    add('rates', rates == ['1234 steps/s', '1.5 steps/s', '2.5 s per step', '4.17 min per step', ''], rates)
    build = 'build failed: no mesh'
    lost = [lost_run_text('sweep P =', value, text) for value, text in ((1, build), (2, build), (3, 'singular'))]
    errors = distinct_errors([build, lost[0], build, lost[1], lost[2], f'study failed: none; first error: {build}'])
    add('errors_once', errors == [f'{build} (sweep P = 1, 2: the results are NaN)',
                                  'singular (sweep P = 3: the results are NaN)']
        and distinct_errors([build, f'study failed: {build}']) == [build], errors)
    field = np.zeros(4)
    result = plain_scalars({'rows': [[np.int64(3), np.bool_(True), np.float32(0.5), 1.0, None]], 'field': field})
    add('plain_rows', json.dumps(result['rows']) == '[[3, true, 0.5, 1.0, null]]' and result['field'] is field)


def _build_memory_checks(add):
    """The memory warning of made-up build ledgers: estimate 1 MiB of device arrays and 100 MiB of host items."""
    from types import SimpleNamespace

    from .builder import _estimate_check_message, _memory_record
    mib = 1 << 20

    def warning(kind, held, device=1):
        record = {'kind': kind, 'total_bytes': held * mib, 'peak_bytes': held * mib, 'start_free_bytes': 0}
        estimate = {'gpu_steady': device * mib, 'gpu_build_peak': device * mib, 'host': 100 * mib}
        return _estimate_check_message(_memory_record(SimpleNamespace(as_record=lambda: record), estimate, True))
    add('cpu_host_items', warning('cpu', 190) == '', warning('cpu', 190))
    text = 'kept 101.0 MiB estimated, 400.0 MiB held (+296%)'
    add('cpu_unlisted_array', text in warning('cpu', 400), warning('cpu', 400))
    add('cpu_overbooked', 'kept 300.0 MiB estimated, 50.0 MiB held (-83%)' in warning('cpu', 50, device=300),
        warning('cpu', 50, device=300))
    add('gpu_pool', 'kept 1.0 MiB estimated, 190.0 MiB held' in warning('gpu', 190), warning('gpu', 190))


def _start_point_checks(add):
    """The derived series of a made-up run in time whose solver reports its scalars only from the first step on."""
    from types import SimpleNamespace

    import numpy as np

    from ..core.renderer import FieldInfo
    from .field_data import FieldData
    from .session import Session
    from .spec import DerivedValueSpec
    from .study import _SnapshotRecorder
    texts = {'flow': 'heat_Q', 'twice': '2*flow', 'never': 'heat_never', 'wrong': 'heat_typo + 1', 'split': '1/t'}
    field = FieldData('heat', 'T', np.zeros((1, 1), np.float32), (0.0, 1.0, 0.0, 1.0),
                      FieldInfo('T', 'Temperature', 'K', primary=True), 0.0, None)

    class MadeSession(Session):
        """Session of one solver 'heat' (scalar outputs Q and never) without a mesh or a build."""

        def __init__(self, scalars):
            derived = [DerivedValueSpec(name, text, operation='expression') for name, text in texts.items()]
            self.spec = SimpleNamespace(derived_values=derived, analytic_curves=[],
                                        study=SimpleNamespace(stored_cuts=[], stored_fields=['heat.T']))
            self.runner = SimpleNamespace(couplings=[], physics={}, tick=0, t=0.0)
            self.physics = {'heat': SimpleNamespace(scalars=lambda: scalars)}
            self.domain, self.parameters, self.features = SimpleNamespace(dimensions=2), {}, {}
            self._scalar_names = {'heat_Q': ('heat', 'Q'), 'heat_never': ('heat', 'never')}
            self.snapshots, self.keep_solutions, self.closed = [], False, False
            self._parent = self._field_reads = self._plane_reads = self._time_within_step = None

        def available_fields(self):
            return [('heat', SimpleNamespace(name='T'))]

        def window_shape(self, physics=None):
            return 1, 1

        def stored_field(self, *_arguments, **_options):
            return field

    def check(label, before, after, expected, axis='time'):
        """expected: the names warned of at the start and at the end, for the scalars reported there."""
        scalars, events, told = dict(before), [], []
        session = MadeSession(scalars)
        recorder = _SnapshotRecorder(session, events.append, series_axis=axis)
        for tick in (0, 4):
            if tick:
                scalars.clear()
                scalars.update(after)
            session.runner.tick, session.runner.t = tick, 0.5 * tick
            recorder.record(final=tick > 0, wavelength=1e-6)
            told.append(' '.join(event.message.split("'")[1] for event in events))
            events.clear()
        series = recorder.derived_series()['series']
        wanted = [2.0 * record.get('Q', np.nan) for record in (before, after)]
        add(label, told == expected and np.array_equal(series['twice'], wanted, equal_nan=True),
            {'told': told, 'twice': series['twice']})
    check('start_is_quiet', {}, {'Q': 3.0}, ['wrong split', 'never'])
    check('never_reported', {}, {}, ['wrong split', 'flow twice never'])
    check('lost_later', {'Q': 1.0}, {}, ['wrong split', 'flow twice never'])
    check('first_wavelength', {}, {'Q': 3.0}, ['flow twice never wrong split', ''], axis='wavelength')


def _check_result_warnings(_results_by_name):
    """Two runs' results of made-up solvers through the log of one study, and their digests."""
    from types import SimpleNamespace

    from ..io.results_io import result_digest
    from .study import LogEvent, SweepStep, _WarningLog, tell_result_warnings
    checks, events = SubChecks(), []
    log = _WarningLog(events.append)
    table = {'kind': 'table', 'columns': ['a'], 'units': ['1'], 'rows': [[1.0]]}

    def session(*messages, finished=True):
        return SimpleNamespace(physics={'film': SimpleNamespace(runtime_warnings=list(messages)),
                                        'other': SimpleNamespace()}, warning_log=log, run_finished=finished)

    def lines():
        found = [(event.level, event.message) for event in events]
        events.clear()
        return found
    for _build in range(2):   # of two sweep values: said once
        log(LogEvent('warning', "physics 'film': coarse at 2 m", of_build=True))
    log(LogEvent('info', 'thin'))
    found = lines()
    checks.add('builds_say_a_line_once', len(found) == 2, found)
    results = {'film.a': {**table, 'warnings': ['thin', 'coarse at 2 m'], 'notes': ['by hand']},
               'film.b': {**table, 'warnings': ('thin',)}, 'film.c': table}
    tell_result_warnings(session('late', finished=False), results)
    checks.add('quiet_during_a_run', lines() == [])
    tell_result_warnings(session('coarse at 2 m', 'late'), results)
    found = lines()
    checks.add('told', found == [('warning', "physics 'film': late"), ('warning', 'film.a: thin'),
                                 ('info', 'film.a: by hand'), ('warning', 'film.b: thin')], found)
    results['film.a']['warnings'].append('at the second value')
    tell_result_warnings(session('late'), results)
    found = lines()
    checks.add('once_per_study', found == [('warning', 'film.a: at the second value')], found)
    checks.add('summary', log.warnings == ["physics 'film': coarse at 2 m", "physics 'film': late", 'film.a: thin',
                                           'film.b: thin', 'film.a: at the second value'], log.warnings)
    for index, wavelength in enumerate((1.5, 1.6)):   # sweep values that differ in a number of the line: one range
        log(SweepStep(index, 2, 'p', wavelength))
        log(LogEvent('warning', f"data of 'x2' hold at 1.06 um, used at {wavelength} um", of_build=True))
    log.tell_repeated()
    merged = "data of 'x2' hold at 1.06 um, used at 1.5 .. 1.6 um (said 2 times in the study)"
    found = [event for event in events if isinstance(event, LogEvent)]
    checks.add('range_of_a_sweep', [event.message for event in found[1:]] == [merged]
               and found[1].replaces == (found[0].message,), [event.message for event in found])   # first one, all
    checks.add('range_in_the_summary', [text for text in log.warnings if "'x2'" in text] == [merged], log.warnings)
    plain = {'kind': 'table', 'columns': ['a'], 'units': ['1'], 'n_rows': 1, 'rows': [[1.0]]}
    checks.add('digest', result_digest(results['film.b']) == {**plain, 'warnings': ['thin']})
    checks.add('plain_digest', result_digest(table) == result_digest({**table, 'warnings': []}) == plain)
    _run_text_checks(checks.add)
    _build_memory_checks(checks.add)
    _start_point_checks(checks.add)
    _broken_record_checks(checks.add)
    _growing_checks(checks.add)
    return checks.result()


def _growing_checks(add):
    """The line about negative Qs of made-up resonances: names the Qs in doubt, leaves a mode of the absorbing layer and
    a lossless unit cell alone, silent with a negative loss that the user asked for."""
    from types import SimpleNamespace

    from .growing_modes import growing_line
    from .schema import get_registry
    from .study import _is_decay

    def told(*found, physics='em_fdfd_3d', settings=None, loss=0.0):
        spec = SimpleNamespace(
            physics=[SimpleNamespace(name='p', type=physics, settings=settings or {}, features=[])],
            materials=[SimpleNamespace(properties={'loss_factor': loss})],
            solver_defaults=SimpleNamespace(model_check='warning'))
        session = SimpleNamespace(spec=spec, context=SimpleNamespace(registry=get_registry(), parameters={}))
        return growing_line(session, 'p', [SimpleNamespace(q_factor=quality, pml_fraction=share, q_limit=1e13)
                                           for quality, share in found], _is_decay)
    line = told((-4e4, 1e-3), (3e5, 1e-3), (200.0, 1e-3))
    add('growing', line[0] == 'warning' and 'resonance 2' in line[1] and 'resonance 3' not in line[1], line)
    line = told((-30.0, 0.4), (3e5, 1e-3))
    add('growing_layer', line[0] == 'warning' and 'resonance 2' not in line[1], line)
    add('growing_cell', told((-4e7, 0.0), (1e8, 0.0), settings={'bc_x_lo': 'periodic'})[0] == 'info')
    add('growing_none', told((1e5, 0.0), (-1e14, 0.0)) is None)
    add('growing_gain', told((-50.0, 0.0), physics='membrane', loss=-0.1) is None
        and told((-50.0, 0.0), physics='membrane', loss=0.1) is not None)


def _broken_record_checks(add):
    """A solver record of an unknown name is an error of its own: the record beside it is judged."""
    from types import SimpleNamespace

    from .conservation import conservation_messages, conservation_record
    records = [{'check': 'no such balance', 'residual': 0.0}, {'check': 'heat_balance', 'residual': 0.01}]
    solver = SimpleNamespace(conservation_records=lambda: records)
    record = conservation_record(SimpleNamespace(closed=False, physics={'film': solver}), None, {})
    warned, failed, broken = conservation_messages(record)
    add('broken_record', record['status'] == 'error' and [entry['check'] for entry in record['checks']] == [
        'heat_balance'] and len(warned) == len(broken) == 1 and not failed and 'no such balance' in broken[0], record)


def _raised(read, *arguments):
    """(exception class name, text) of read(*arguments), ('', '') when it returns."""
    try:
        read(*arguments)
    except Exception as exc:   # noqa: BLE001 - whatever it raises is compared
        return type(exc).__name__, str(exc)
    return '', ''


def _check_kept_warnings(checks):
    """A film around a disk on a post that the model cannot know as a solid: the check warns of the film between
    them, and so do the exceptions of a run that fails later, in its study or in its build."""
    from .. import api
    from ..physics.superfluid.selftests import coated_resonator_spec
    spec = coated_resonator_spec()
    post = next(material for material in spec.materials if material.selection == ['post'])
    post.library, post.properties = None, {'eps_r': 4.0}
    said = f"the material '{post.name}' has no data of a solid"
    failures = []

    def fails(settings, **values):
        settings.update(values)
        try:
            api.run(spec, backend='cpu').close()
        except Exception as error:   # noqa: BLE001 - its text is compared
            failures.append(''.join([type(error).__name__, ': ', str(error), *getattr(error, '__notes__', ())]))
    texts = [issue['message'] for issue in api.check(spec)['issues']]
    checks.add('check_warns', sum(said in text for text in texts) == 1, texts)
    fails(spec.physics[0].settings, mean_thickness=4e-6)       # thicker than any film that comes to rest
    fails(spec.study.settings, n_resonances=-1)
    checks.add('failed_run_warns', len(failures) == 2 and failures[0].startswith('RunError')
               and failures[1].startswith('ModelError') and all(text.count(said) == 1 for text in failures), failures)
    spec.study.settings['n_resonances'] = 1
    spec.physics[0].features.append(FeatureSpec('bare', 'uncoated_solid', selection=['post']))
    checks.add('remedy_works', not any(said in issue['message'] for issue in api.check(spec)['issues']))


def _check_ended_runs(_results_by_name):
    """A film that no wave can cross fails in its study; the same film without vortices is stopped before its solve,
    then completes with a result that an eigenfrequency study does not give."""
    import tempfile
    from pathlib import Path

    from .. import api
    from ..physics.superfluid.selftests import _disk_spec
    checks = SubChecks()

    def film(name, type_name, **params):
        spec = _disk_spec(1)
        spec.meshes[0].dx = 5e-6   # no value is compared
        spec.physics[0].features.append(FeatureSpec(name, type_name, params=params))
        return spec

    def compare(label, results, expected, wanted):
        texts = [_raised(results.field, 'film_eta_re'), _raised(results.result, 'film.modes'),
                 _raised(results.figure, 'film.film_eta_re', Path(folder) / 'figure.png')]
        checks.add(label, results.result_names() == [] and all(name in expected and wanted in text
                                                               for name, text in texts), texts)
    with tempfile.TemporaryDirectory() as folder:
        for label, spec, limit, wanted in (
                ('failed', film('swirl', 'vortex', positions=[[22e-6, 22e-6]], quantum_number=10000), None,
                 "the run failed: ValueError: superfluid film 'film': around a vortex"),
                ('stopped', film('history', 'energy_history'), 1e-9, 'the run ended timeout: stopped after')):
            with api.run(spec, out_dir=folder, backend='cpu', max_wall_time=limit, raise_on_failure=False) as results:
                compare(f'{label}_live', results, ('ResultNotSolved',), wanted)
            compare(f'{label}_closed', results, ('KeyError',), wanted)
            loaded = api.Results.load(folder)
            compare(f'{label}_loaded', loaded, ('KeyError',), wanted)
            checks.add(f'{label}_warnings', results.warnings == loaded.warnings == loaded.summary()['warnings'],
                       [results.warnings, loaded.warnings])
        with api.run(film('swirl', 'vortex', positions=[[22e-6, 22e-6]], quantum_number=10000), backend='cpu',
                     raise_on_failure=False) as results:   # no out_dir: the failed study returns all the same
            summary = results.summary()
            checks.add('failed_returns', results.status == 'failed' and 'around a vortex' in summary['message']
                       and 'Traceback' in summary['traceback'], summary['message'])
        try:   # a run that cannot start: nothing is built
            api.run(spec, out_dir=folder, backend='cpu', parameters={'unknown': '1'})
            raised = None
        except api.RunError as error:
            raised = error
        checks.add('failure_raises', raised is not None and "'unknown'" in str(raised) and len(raised.errors) == 1
                   and raised.results.summary()['status'] == 'failed', str(raised))
        with api.run(spec, out_dir=folder, backend='cpu', snapshots=False) as results:
            names = results.result_names()
            kinds = [results.result(name)['kind'] for name in names]
            rows, table = results.rows('film.modes'), results.result('film.modes')
        loaded = api.Results.load(folder)
        checks.add('names_agree', kinds and names == results.result_names() == loaded.result_names()
                   and 'film.history' not in names, {'live': names, 'loaded': loaded.result_names()})
        checks.add('table_rows', rows == results.rows('film', 'modes') == loaded.rows('film.modes')
                   and [list(row.values()) for row in rows] == [list(row) for row in table['rows']]
                   and all(list(row) == list(table['columns']) for row in rows), rows)
        checks.add('reason_kept', 'time_dependent' in _raised(loaded.result, 'film.history')[1])
    _check_kept_warnings(checks)
    return checks.result()


PROGRESS_SELFTEST_CASES = (
    SelfTestCase(
        name='ended_runs',
        label='Results of runs that failed or were stopped',
        description='CPU, inside the check: a helium film on a disk with a vortex of 10000 quanta (its '
                    'eigenfrequency study refuses such a flow), and stopped by max_wall_time before its solve: '
                    'field(), result() and figure() of the live, closed and loaded Results raise with the cause (no '
                    'field of zeros), and no result is listed. Completed with an energy_history, which only a '
                    'time_dependent study gives: result_names() is the same list live, closed and loaded, each entry '
                    'readable. A film between a disk and a post of a material without the data of a solid: check warns, '
                    'the exception of a run that fails in its study or its build repeats it, and the remedy silences it. '
                    'The failed study returns its Results without out_dir too (raise_on_failure False). '
                    'A run that cannot start raises a RunError with its errors and Results, also with out_dir. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_ended_runs,
        backends=('cpu',),
        max_wall_time=60.0),
    SelfTestCase(
        name='result_warnings',
        label='Run log: warnings of computed results',
        description="CPU, inside the check, nothing is solved: 'warnings' and 'notes' of made-up results and the "
                    'runtime_warnings of their solvers reach the log of a study once each, also over a second sweep '
                    "value; texts the study has logged are not repeated; a result's digest keeps its warnings and is "
                    'unchanged without any. A made-up build whose memory exceeds the device arrays warns on the cpu '
                    'backend only beyond the host items too. The derived series of a made-up run in time stays quiet '
                    'about a scalar output missing only before the first step, and warns once of one that is missing '
                    'later or never comes, of a wrong name and of a division by zero. Made-up failures of a sweep '
                    'become one error text each with the values they cost, study events print as short lines, and '
                    'numpy scalars in a table become plain numbers. A balance of an unknown name is an error '
                    'and the one beside it is still judged. Made-up resonances with a negative Q warn of the other Qs '
                    'as large, not in a lossless unit cell or with a gain that was asked for. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_result_warnings,
        backends=('cpu',),
        max_wall_time=10.0),
    SelfTestCase(
        name='progress_pause',
        label='Run progress: a pause is not run time',
        description='CPU, inside the check: study.run_clock across a RunControl checkpoint paused for '
                    f'{_PAUSE_SECONDS:g} s in a worker thread advances < 0.1 s while the wall clock advances >= '
                    f'{_PAUSE_SECONDS:g} s '
                    '(resumed, and cancelled while paused), an unpaused checkpoint adds no paused time; the '
                    f'heating of a small block paused {_PAUSE_SECONDS:g} s after its first stepping Progress ends '
                    f'with Progress.wall_elapsed >= {_PAUSE_SECONDS:g} s below '
                    'summary wall_time and ticks_per_second = tick / wall_elapsed (5 %), and warnings its results give '
                    'afterwards are in its log once; app_state RunStatus on a '
                    'fake clock gives a sweep the time remaining of the running time (paused spans, closed and open, '
                    "left out); the terminal's line about the time left on made-up paces (even, growing, of a sweep, "
                    'nothing for a peak search or uncounted pieces). error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_progress_pause,
        backends=('cpu',),
        max_wall_time=120.0),
)
