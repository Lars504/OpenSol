"""CPU self-tests of run progress across a pause: study.run_clock leaves out the time a thread waits paused in
RunControl.checkpoint (also when cancelled while paused), a paused transient run's Progress wall times and rates
count running time only while summary wall_time stays the wall clock, and app_state.run_status takes the paused
time off a sweep's time remaining; registered by study.register."""
import threading
import time

from .schema import SelfTestCase
from .selftest_helpers import SubChecks, no_runs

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
    """The transient_heat_sink template on the CPU, paused for _PAUSE_SECONDS after its first stepping Progress."""
    from .study import Progress, RunControl, StudyFailed, StudyFinished, release_session, run_study
    from .templates import make_template
    spec = make_template('transient_heat_sink')
    spec.title = 'Self-test: progress across a pause'
    spec.solver_defaults.backend = 'cpu'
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
    finally:
        release_session(None, session)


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
                               stage_elapsed=None)
    status.progress(progress, False)   # 20 s running: 10 before the pause, 10 after it
    shown = [status.fields['eta']]
    now[0] = 90.0
    status.paused_changed(True, True)
    now[0] = 500.0
    status.progress(progress, True)    # still paused: 30 s running, the open pause left out too
    shown.append(status.fields['eta'])
    expected = [eta_text(0.25, 20.0), eta_text(0.25, 30.0)]
    add('sweep_eta_excludes_pause', shown == expected, {'eta': shown, 'expected': expected})


def _check_progress_pause(_results_by_name):
    """Failed sub-checks (error = their count, tolerance 0)."""
    checks = SubChecks()
    _clock_checks(checks.add)
    _status_checks(checks.add)
    _run_checks(checks.add)
    return checks.result()


PROGRESS_SELFTEST_CASES = (
    SelfTestCase(
        name='progress_pause',
        label='Run progress: a pause is not run time',
        description=f'CPU, inside the check: study.run_clock across a RunControl checkpoint paused for {_PAUSE_SECONDS:g} '
                    f's in a worker thread advances < 0.1 s while the wall clock advances >= {_PAUSE_SECONDS:g} s '
                    '(resumed, and cancelled while paused), an unpaused checkpoint adds no paused time; the '
                    f'transient_heat_sink template paused {_PAUSE_SECONDS:g} s after its first stepping Progress ends '
                    f'with Progress.wall_elapsed >= {_PAUSE_SECONDS:g} s below '
                    'summary wall_time and ticks_per_second = tick / wall_elapsed (5 %); app_state RunStatus on a '
                    'fake clock gives a sweep the time remaining of the running time (paused spans, closed and open, '
                    'left out). error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_progress_pause,
        backends=('cpu',),
        max_wall_time=120.0),
)
