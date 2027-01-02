"""The cases of a parameter study or a plain sweep beside each other on the cpu: whole cases in helper processes
(model.case_process), as many as the cores and the free memory allow, handed back in the order of the study."""
# Who computes what: this process the first case (its time tells whether helpers pay, its counted memory how many fit)
# and the last one (its session stays open: the results, pictures and the page read it), the helpers those between.
# What a case says is recorded where it is computed (CaseLog) and told when its turn comes, so the log, the table, the
# times and the kept fields are those of a run one after another.
# Threads: every case gets cores / cases at once, also those before the first helper starts, and no factor analysis of
# an earlier case, and numba is loaded before any of them assembles (many kernels take their numba twin only once it
# is): which case ran where, and when, never shows in the digits.
# Memory: a case waits after its mesh is built until its counted memory fits beside what the running ones may still take
# (their counted memory less what they have grown by) and the reserve; a case alone always runs.
import collections
import contextlib
import io
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from ..core import host_memory, run_times
from ..core.child_process import output_environment, start_process, stop_process
from ..core.gpu_memory import format_bytes
from ..core.iteration_log import IterationLog, activated, active_log
from ..core.kernels import numba_available
from ..core.machine import THREAD_VARIABLES, physical_cores, thread_limit
from ..core.memory_shortage import HOST, MemoryShortage
from ..solvers.host_direct import forget_host_analyses, held_threads
from .builder import build as build_model
from .kept_fields import kept_run_indices
from .meshing import backend_memory
from .parameter_study import resolve_parameter_study
from .reference_parameters import model_parameters
from .result_views import count_text
from .schema import resolve_values, solver_backend
from .definition_helpers import around_resonance
from .study import (BuildFailed, Built, Cancelled, LogEvent, Progress, StudyStarted, _build_and_run, _clamped_fraction,
                    _feature_results, _parity_sectors_requested, _RunFailure, _RunOutcome, parameter_set_spec,
                    run_clock, run_inner_sweep, sweep_value_spec, sweep_values_of)
from .study_sampling import _STAGE, run_line

START_SECONDS = 3.0        # a helper process needs about this long before its first case (imports)
HINT_SECONDS = 60.0        # time left from which a run one after another names jobs
RESERVE_FRACTION = 0.1     # of the memory of this computer stays free for other programs
_PERIOD = 0.25             # s between two looks at the memory and the pause button
_PROGRESS_PERIOD = 0.5     # s between two Progress events while this process waits
_ERROR_TAIL = 2000         # characters of a helper's error output that its failure quotes
_PACKAGE_PARENT = Path(__file__).resolve().parents[2]


# ---- which studies ----
def serial_reason(spec, registry, build) -> str:
    """Why the cases of this study run one after another whatever `jobs` says; '' when they may run side by side."""
    study = spec.study
    if study.estimation is not None:
        return 'an estimation chooses every step from the results of the one before'
    if study.adaptation is not None:
        return 'every refinement level starts from the one before'
    varied = study.parameter_study or study.sweep   # with both the runs are the cases, each with its own sweep
    if varied is None:
        return 'this study has one case'
    if solver_backend(spec) != 'cpu':
        return 'the graphics card takes one case at a time'
    if varied.reuse_build:
        return 'reuse_build runs every case on the one build'
    if getattr(varied, 'continue_previous', False):
        return 'continue_previous starts every value from the one before'
    if getattr(varied, 'peak_value', None):
        return 'the peak search chooses every value from the results before it'
    settings = resolve_values(registry.study_type(study.type).params, study.settings, model_parameters(spec))
    within = study.sweep is not None and study.parameter_study is not None
    if settings.get('warm_start') and not within:
        return 'warm_start starts every case from the one before'
    if (around_resonance(settings) or settings.get('follow_resonance')
            or any(physics.settings.get('follow_mode') for physics in spec.physics)):
        return 'a resonance or mode is followed from case to case'
    if study.sweep is not None and _parity_sectors_requested(spec, registry):
        return 'a sweep with parity sectors has no parallel form (a parameter study with method list has)'
    if build is not None and not getattr(build, 'builds_as_usual', False):
        return 'this program builds its models itself'
    if host_memory.available_bytes() is None:
        return 'the free memory of this computer is not known'
    return ''


def tell_serial(spec, registry, build, emit) -> None:
    """An info line for a run with jobs whose cases run one after another all the same."""
    try:
        reason = serial_reason(spec, registry, build)
    except Exception:   # settings that do not resolve: the build reports them
        return
    if reason:
        emit(LogEvent('info', f'jobs: one case after another: {reason}'))


# ---- one case, wherever it is computed ----
class IndependentCases:
    """The cases of a sweep or parameter study, each computed without the others."""

    def __init__(self, spec, registry):
        self.spec, self.registry = spec, registry
        self._resolved = None
        if spec.study.parameter_study is None:
            self._parameter, self._values = sweep_values_of(spec)
            self.count, self._kept = len(self._values), spec.study.sweep.keep_fields is True
        else:
            self._resolved = resolve_parameter_study(spec, model_parameters(spec))[0]
            self._inner = spec.study.sweep is not None
            self._sectors = _parity_sectors_requested(spec, registry)
            self.count = len(self._resolved.labels)
            self._kept = spec.study.parameter_study.keep_fields is True and set(kept_run_indices(self.count))

    def label(self, index) -> str:
        return f'run {index + 1}' if self._resolved else f'{self._parameter} = {self._values[index]:g}'

    def _keeps_fields(self, index) -> bool:
        return self._kept if isinstance(self._kept, bool) else index in self._kept

    def compute(self, index, build, emit, control, service, on_session, previous=None) -> tuple:
        """(SentCase without what the log, the clock and the builds add, the open session or None)."""
        results = builds = None
        if self._resolved is None:
            value = self._values[index]

            def prepare(session):
                session.sweep_point = (index, value)

            def finish(session, summary):
                return {} if summary['status'] == 'cancelled' else _feature_results(session, emit, summary)

            outcome = _build_and_run(sweep_value_spec(self.spec, self._parameter, value), self.registry, build, emit,
                                     control, service, on_session, previous=previous, started=True, prepare=prepare,
                                     finish=finish)
            results = outcome.extra
        else:
            emit(LogEvent('info', run_line(self._resolved, index)))
            run_spec = parameter_set_spec(self.spec, self._resolved.run_values(index))
            if self._inner:
                outcome = run_inner_sweep(run_spec, self.registry, build, emit, control, service, on_session, previous,
                                          True)
                if outcome.summary is not None:   # the study reads the table of the points, no result of them
                    sweep = outcome.summary['sweep']
                    sweep.update({name: [] for name in ('results', 'derived_series', 'derived_extremes')})
            elif self._sectors:
                from .study_sectors import _merge_runs, _run_sectors   # it imports study's helpers, as this module
                outcome = _run_sectors(run_spec, self.registry, build, emit, control, service, on_session, previous,
                                       True)
                builds = outcome.builds
                summary = None if outcome.failure is not None else _merge_runs(run_spec, outcome, emit)
                outcome = _RunOutcome(outcome.session, summary, None, outcome.failure, True, True, True)
            else:
                outcome = _build_and_run(run_spec, self.registry, build, emit, control, service, on_session,
                                         previous=previous, started=True)
        snapshots = [] if outcome.session is None or outcome.failure is not None or not self._keeps_fields(index) else [
            replace(snapshot, solutions={}) for snapshot in outcome.session.snapshots]
        return SentCase(index, outcome.summary, results, outcome.failure, outcome.ran,
                        int(outcome.built) if builds is None else builds, snapshots), outcome.session


@dataclass
class SentCase:
    """What a case hands to the study loop (plain data: it crosses processes)."""
    index: int
    summary: dict | None
    results: dict | None           # a sweep's feature results
    failure: object                # study._RunFailure or None
    ran: bool
    builds: int
    snapshots: list                # of a run whose fields are kept
    log: list = field(default_factory=list)            # CaseLog.calls
    iterations: list = field(default_factory=list)     # IterationLog.records
    passes: list = field(default_factory=list)         # of its clock
    build_times: list = field(default_factory=list)    # study.build_times of its builds (another process)


class CaseLog:
    """Stands in for the log of the study (study._WarningLog) while a case is computed out of turn: keeps what it is
    told, for `replay`. Live frames go to `live` at once, Progress to on_progress."""

    def __init__(self, on_progress, live=None):
        self.calls, self._told_once = [], set()
        self._on_progress, self._live = on_progress, live

    def __call__(self, event):
        if isinstance(event, Progress):
            self._on_progress(_clamped_fraction(event))
        elif isinstance(event, (LogEvent, Built, BuildFailed)):
            self.calls.append(('emit', (event,)))
        elif self._live is not None:
            self._live(event)

    def next_run(self):
        self.calls.append(('next_run', ()))

    def tell(self, *args):
        self.calls.append(('tell', args))

    def tell_solver(self, *args):
        self.calls.append(('tell_solver', args))

    def first(self, key, *others) -> bool:
        first = self._told_once.isdisjoint((key, *others))
        self._told_once.add(key)
        if first:
            self.calls.append(('first', (key, *others)))
        return first


def replay(calls, log) -> None:
    """Tell `log` what a CaseLog kept; the line after a `first` only when it is the first of the whole study too."""
    skips = False
    for name, args in calls:
        if name == 'emit':
            if not skips:
                log(*args)
            skips = False
        elif name == 'first':
            skips = not log.first(*args)
        else:
            getattr(log, name)(*args)


# ---- helper processes ----
class _Helper:
    """One helper process and the thread that reads what it sends."""

    def __init__(self, pool, first_message, threads):
        self.index = None        # the case it computes
        self.held = 0            # its memory [bytes]
        self.ready = self.ended = False
        self._errors = tempfile.TemporaryFile()
        self.process = start_process([sys.executable, '-m', 'open_sol.model.case_process'], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self._errors, env=_helper_environment(threads))
        self._writing = threading.Lock()
        threading.Thread(target=self._serve, args=(pool, first_message), name='open_sol-case', daemon=True).start()

    def _serve(self, pool, first_message):
        self.send(first_message)
        unread = ''
        while True:
            try:
                message = pickle.load(self.process.stdout)
            except (EOFError, pickle.UnpicklingError):   # the end of the stream, also inside a message
                break
            except Exception as error:   # a class that does not survive the way
                unread = f'its results could not be read: {type(error).__name__}: {error}'
                stop_process(self.process)
                break
            pool._on_message(self, *message)
        code = self.process.wait()
        self.process.stdout.close()
        self._errors.seek(0, io.SEEK_END)
        self._errors.seek(max(0, self._errors.tell() - _ERROR_TAIL))
        tail = self._errors.read().decode('utf-8', errors='replace').strip()
        self._errors.close()
        pool._on_end(self, code, tail, unread)

    def send(self, message):
        try:
            with self._writing:
                pickle.dump(message, self.process.stdin, protocol=pickle.HIGHEST_PROTOCOL)
                self.process.stdin.flush()
        except (OSError, ValueError):   # it has ended: _serve tells
            pass


def _helper_environment(threads) -> dict:
    """Environment of a helper: its threads set before its libraries load, never above what the user's own variables
    allow."""
    environment = {**os.environ, **output_environment(), 'PYTHONPATH': os.pathsep.join(
        filter(None, (str(_PACKAGE_PARENT), os.environ.get('PYTHONPATH')))),
        'OPEN_SOL_CPU_KERNELS': 'auto' if numba_available() else 'numpy'}   # set_numba of this process too
    for name in THREAD_VARIABLES:
        given = environment.get(name, '')
        given = int(given) if given.isdecimal() and int(given) else None
        if given is not None or name in ('OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):   # the other two follow OpenMP's
            environment[name] = str(threads if given is None else min(threads, given))
    return environment


def definition_names(registry) -> list:
    """Names of everything registered: a helper process must know the same."""
    return [[item.name for item in items] for items in (registry.physics_types(), registry.coupling_types(),
                                                        registry.study_types(), registry.solver_types())]


@dataclass
class _Running:
    """A case that is being computed: helper None = in this process."""
    helper: object
    need: int | None = None      # its counted host memory [bytes], None before its mesh is built
    waits: bool = False          # for memory
    granted: bool = False
    base: int = 0                # memory of its process when it was let go on
    fraction: float = 0.0


@dataclass
class TakenCase:
    """A finished case in its turn: SentCase's fields; live: its session is the open one. replay() first."""
    sent: SentCase
    live: bool
    replay: object

    def __getattr__(self, name):
        return getattr(self.sent, name)


# ---- the study's side ----
@contextlib.contextmanager
def opened_cases(spec, registry, build, emit, control, service, on_session):
    """The StudyCases of a study loop, closed (every helper ended) however the loop ends."""
    jobs = 1 if control.jobs == 1 or serial_reason(spec, registry, build) else control.jobs
    cases = StudyCases(spec, registry, build, emit, control, service, on_session, jobs)
    try:
        yield cases
    finally:
        cases.close()


class StudyCases:
    """What a study loop asks for each of its cases: `take` gives one that is done, or none: then the loop computes it,
    with `build` and `emit` of this object. Everything but `take`, `build`, `emit` and `close` runs on helper threads,
    under self._state."""

    def __init__(self, spec, registry, build, emit, control, service, on_session, jobs):
        self._spec, self._registry, self._emit = spec, registry, emit
        self._control, self._service, self._on_session = control, service, on_session
        self._build, self._jobs = build or build_model, jobs
        self._slots, self._possible = 1, 1    # cases at once: now, and with jobs 'auto'
        self._closing = self._stopped = False
        self._state = threading.Condition()
        self._helpers, self._running, self._done = [], {}, {}
        self.build, self.emit = build, emit
        if jobs == 1:
            return
        self._cases = IndependentCases(spec, registry)
        self._count = self._cases.count
        self._names = definition_names(registry)
        self._times, self._iterations = run_times.active(), active_log()
        self._cores = physical_cores()
        self._free_at_start, self._total = host_memory.available_bytes(), host_memory.total_bytes() or 0
        self._own_bytes = host_memory.current_and_peak_bytes()[0] or 0   # what a helper takes before its first case
        self._reserve = int(RESERVE_FRACTION * self._total)
        self._threads, self._held = None, None
        self._helps = False             # helpers compute cases
        self._open = collections.deque()   # cases for the helpers
        self._alone = False             # one case at a time: the system ended one for its memory
        self._failed_starts, self._why_stopped = 0, ''
        self._current, self._case_start, self._pace = None, 0.0, 0.0
        self._largest_need = 0
        self._last = None               # the last case, computed here ahead of its turn
        self._session = None
        self._paused, self._manager = False, None
        self._peak_bytes, self._helper_cases, self._helper_seconds = 0, 0, 0.0
        self._clock_start, self._next_progress = run_clock(), 0.0
        self.build, self.emit = self._gated_build, self._own_emit

    # ---- the loop's side (its thread) ----
    def take(self, index, session) -> tuple:
        """(TakenCase or None: compute it yourself, the open session). `session`: the loop's open one."""
        if self._jobs == 1:
            return None, session
        self._session = session
        with self._state:
            self._end_own_case()
        if index == 1:
            self._tell_hint()
        if index == 0 and self._count == 2 and self._jobs is not None:   # no case is left to measure: both at once
            self._plan(0)
            if self._slots > 1:
                self._begin(0)
                self._emit(StudyStarted())
        if self._helps:
            if self._last is None and not self._stopped and not self._compute_last():
                return None, self._session
            if not self._wait(lambda: index in self._done or (self._stopped and index not in self._running)):
                return None, self._session
            if index in self._done:
                return self._taken(index), self._session
            self._last = None   # no helper is left and none can be started: go on as without them
            self._done.pop(self._count - 1, None)   # its session goes with the next build
            if self._why_stopped:
                self._emit(LogEvent('warning', f'jobs: the other cases run one after another: {self._why_stopped}'))
                self._why_stopped = ''
        with self._state:
            self._current, self._case_start = index, time.perf_counter()
            self._running[index] = _Running(None)
            if index in self._open:
                self._open.remove(index)
        return None, self._session

    def _end_own_case(self):
        if self._current is not None:
            self._running.pop(self._current, None)
            self._pace = max(self._pace, time.perf_counter() - self._case_start)
            self._current = None

    def close(self):
        """End the helpers, give this process its threads back and keep the record of the run's times."""
        if self._jobs == 1:
            return
        with self._state:
            self._closing = True
            helpers = list(self._helpers)
            self._state.notify_all()
        for helper in helpers:
            stop_process(helper.process)
        if self._manager is not None:
            self._manager.join()
        if self._held is not None:
            self._held.__exit__(None, None, None)
        if not self._helper_cases:
            return
        wall = run_clock() - self._clock_start
        if self._times is not None:
            self._times.parallel = {'processes': self._slots, 'threads': self._threads, 'cases': self._helper_cases,
                                    'seconds': round(self._helper_seconds, 6), 'peak_bytes': self._peak_bytes}
        together = sum(item.seconds for item in self._times.passes()) if self._times is not None else 0.0
        self._emit(LogEvent('info', f'jobs: {self._count} cases, up to {self._slots} at once with '
                                    f"{count_text(self._threads, 'thread')} each: {wall:.3g} s for {together:.3g} s "
                                    f'of cases, at most {format_bytes(self._peak_bytes)} of memory in all'))

    def _taken(self, index):
        sent, last = self._done.pop(index), index == self._count - 1

        def tell():
            for position, (name, args) in enumerate(sent.log):
                if name == 'emit' and isinstance(args[0], Built) and not last:
                    sent.log[position] = name, (replace(args[0], elsewhere=True),)
            replay(sent.log, self._emit)
            if self._times is not None:
                self._times.add_passes(sent.passes)
            if self._iterations is not None:
                self._iterations.extend(sent.iterations)
            for seconds, stages in sent.build_times:
                self._on_session.add_build(seconds, stages)
            if last and self._session is not None:
                self._session.warning_log = self._emit
        return TakenCase(sent, last, tell)

    def _compute_last(self) -> bool:
        """Compute the last case here and keep what it says, once a helper is there for the others; False when the study
        was cancelled meanwhile."""
        if not self._wait(lambda: self._stopped or not self._open or any(helper.ready for helper in self._helpers)):
            return False
        if self._stopped:
            return True
        index = self._count - 1
        with self._state:
            running = self._running[index] = _Running(None)
        self._current = index

        def on_progress(fraction):
            running.fraction = fraction
            self._tell_progress()
        log = CaseLog(on_progress, live=self._emit)

        def on_session(session):
            self._on_session(session)
            self._session = session
            if session is not None:
                session.warning_log = log
                log.next_run()
        iterations, previous = IterationLog(), self._session
        start = 0 if self._times is None else len(self._times.passes())
        cancelled = False
        try:
            with activated(iterations), run_times.pass_(self._cases.label(index)):
                sent, self._session = self._cases.compute(index, self._gated_build, log, self._control, self._service,
                                                          on_session, previous)
        except Cancelled:   # while it waited for memory
            cancelled = True
        finally:
            with self._state:
                self._end_own_case()
                self._schedule()
        sent = None if cancelled else sent
        if sent is None or (sent.failure is not None and self._control.checkpoint_cancelled()):
            return False
        sent.log, sent.iterations = log.calls, iterations.records()
        sent.passes = [] if self._times is None else self._times.take_passes(start)
        with self._state:
            self._last = self._done[index] = sent
        return True

    def _wait(self, is_done) -> bool:
        """Wait for the helpers, with the loop's checkpoints and a line of state; False when cancelled."""
        with run_times.span(run_times.MODEL_STEP, 'waiting for the cases in other processes'):
            while True:
                with self._state:
                    if is_done():
                        return True
                    self._state.wait(0.05)
                    if is_done():
                        return True
                if self._control.checkpoint_cancelled(self._service):
                    return False
                self._tell_progress(waiting=True)

    def _own_emit(self, event):
        """emit of the cases that the loop computes: with helpers beside it, its Progress becomes that of the study."""
        if isinstance(event, Progress) and self._helps:
            running = self._running.get(self._current)
            if running is not None:
                running.fraction = event.stage_fraction if event.stages == (_STAGE,) else _clamped_fraction(event)
            self._tell_progress()
        else:
            self._emit(event)

    def _tell_progress(self, waiting=False):
        now = time.perf_counter()
        if waiting and now < self._next_progress:
            return
        self._next_progress = now + _PROGRESS_PERIOD
        with self._state:
            running = [item.fraction for item in self._running.values()]
            waits = sum(item.waits for item in self._running.values())
            done = self._count - len(self._open) - len(running) - (
                0 if self._last is not None or self._count - 1 in self._running else 1)
        self._emit(Progress(min((done + sum(running)) / self._count, 1.0), 0.0, 0.0, 0, run_clock() - self._clock_start,
                            0.0, message=f'{done} of {self._count} cases done, {len(running)} running'
                            + (f' ({waits} waiting for memory)' if waits else ''), stages=('cases side by side',),
                            counted=(done, self._count, 'cases'), at_once=self._slots))

    def _tell_hint(self):
        left = (self._count - 1) * self._pace
        if self._jobs is None and self._possible > 1 and left >= HINT_SECONDS:
            self._emit(LogEvent('info', f'the cases run one after another: {self._pace:.3g} s for the first, about '
                                        f'{left / 60.0:.2g} min for the other {self._count - 1}. Up to {self._possible} '
                                        "at once fit this computer: run --jobs auto (api.run(jobs='auto'))"))

    # ---- memory ----
    def _gated_build(self, spec, registry=None, log=None, **options):
        """build callback of the cases computed here: waits for the memory once it is counted."""
        if self._slots > 1:
            forget_host_analyses()

        def on_estimates(estimates):
            need = counted_bytes(spec, estimates)
            if self._threads is None:
                self._plan(need)
            running = self._running.get(self._current)
            if running is None:   # every helper is gone
                return
            with self._state:
                running.need, running.waits = need, True
                self._largest_need = max(self._largest_need, need)
                self._schedule()
            with (run_times.span(run_times.MODEL_STEP, 'waiting for memory') if running.waits
                  else contextlib.nullcontext()):
                while not self._wait_granted(running):
                    self._control.checkpoint(self._service)
                    self._tell_progress(waiting=True)
        if self._helps:
            options['host_budget'] = self._free_at_start
        return self._build(spec, registry=registry, log=log, on_estimates=on_estimates, **options)

    def _wait_granted(self, running) -> bool:
        with self._state:
            return running.granted or self._state.wait_for(lambda: running.granted, 0.05)

    def _plan(self, need):
        """How many cases at once, and with how many threads each."""
        slots = min(self._cores if self._jobs in (None, 'auto') else self._jobs, self._count)
        free = (host_memory.available_bytes() or 0) - self._reserve - need
        fitting = 1 + max(0, free // max(need + self._own_bytes, 1))
        if self._jobs in (None, 'auto'):
            self._possible = min(slots, fitting)
            slots = self._possible if self._jobs == 'auto' else 1
        self._slots, self._threads = slots, max(1, min(self._cores // slots, thread_limit()))
        if slots > 1:
            self._held = held_threads(self._threads)
            self._held.__enter__()
            self._manager = threading.Thread(target=self._manage, name='open_sol-cases', daemon=True)
            self._manager.start()
        elif self._jobs == 'auto':
            self._emit(LogEvent('info', 'jobs: one case after another: '
                                + (f'a second one needs {format_bytes(need + self._own_bytes)} more, '
                                   f'{format_bytes(max(free + need, 0))} can be had' if fitting < 2
                                   else 'this computer has one core')))

    def _schedule(self):
        """Let waiting cases go on, hand out open ones, start helpers (under self._state)."""
        if not self._helps:
            for running in self._running.values():
                running.granted, running.waits = True, False
            self._state.notify_all()
            return
        if self._closing:
            return
        for index in sorted(index for index, running in self._running.items() if running.waits):
            running = self._running[index]
            if not self._fits(running.need, [item for item in self._running.values() if item.granted]):
                break
            running.granted, running.waits = True, False
            running.base = self._held_bytes(running)
            if running.helper is not None:
                running.helper.send(('go',))
        while self._open and not self._paused and not self._stopped:
            busy = list(self._running.values())
            idle = [helper for helper in self._helpers if helper.ready and helper.index is None]
            starting = [helper for helper in self._helpers if not helper.ready]
            if len(busy) + (0 if idle else len(starting)) >= self._slots or not self._fits(
                    self._largest_need + (0 if idle else self._own_bytes), busy + [_Running(None)] * len(starting)):
                break
            if not idle:
                self._start_helper()
                continue
            index = self._open.popleft()
            idle[0].index = index
            self._running[index] = _Running(idle[0])
            idle[0].send(('case', index))
        if not self._open:
            for helper in self._helpers:
                if helper.ready and helper.index is None and not helper.ended:
                    helper.ended = True
                    helper.send(('end',))
        self._state.notify_all()

    def _fits(self, need, beside) -> bool:
        """Whether `need` bytes are free beside what the cases `beside` may still take."""
        if not beside:
            return True
        if self._alone:
            return False
        free = host_memory.available_bytes()
        owed = sum(max(0, (self._largest_need if item.need is None else item.need)
                          - max(0, self._held_bytes(item) - item.base))
                   for item in beside)
        return free is not None and need <= free - owed - self._reserve

    def _held_bytes(self, running) -> int:
        return (host_memory.current_and_peak_bytes()[0] or 0) if running.helper is None else running.helper.held

    # ---- helpers ----
    def _begin(self, first):
        """The cases from `first` on go to helpers, but for the last one."""
        with self._state:
            self._open.extend(range(first, self._count - 1))
            self._helps = True
            for running in self._running.values():
                running.base = self._own_bytes   # it has grown since: what it may still take is what is left
            self._schedule()

    def _manage(self):
        """The thread that watches: starts the helpers once they pay, lets cases go on, hands on a pause."""
        while True:
            with self._state:
                if self._closing:
                    return
                if self._control.paused != self._paused:
                    self._paused = not self._paused
                    for helper in self._helpers:
                        helper.send(('pause' if self._paused else 'resume',))
                self._peak_bytes = max(self._peak_bytes, sum(helper.held for helper in self._helpers)
                                       + (host_memory.current_and_peak_bytes()[0] or 0))
                if self._helps:
                    self._schedule()
                elif not self._paused and self._pays():
                    self._begin(self._current + 1)
                self._state.wait(_PERIOD)

    def _pays(self) -> bool:
        """Whether helpers now save more time than they cost: the next cases take at least as long as the longest so
        far."""
        if self._current is None or self._count - 1 - self._current < 2:
            return False
        pace = max(self._pace, time.perf_counter() - self._case_start)
        saved = pace * (self._count - 1 - self._current) * (1.0 - 1.0 / self._slots)
        return saved > 2.0 * START_SECONDS

    def _start_helper(self):
        try:
            self._helpers.append(_Helper(self, ('study', self._spec, self._names, self._control.timing,
                                                self._free_at_start), self._threads))
        except OSError as error:
            self._stop_helping(f'no process could be started ({error})')

    def _stop_helping(self, why):
        self._stopped, self._why_stopped = True, why
        self._state.notify_all()

    def _on_message(self, helper, kind, *content):
        with self._state:
            running = self._running.get(helper.index)
            if kind == 'ready':
                helper.ready = True
            elif kind == 'refused':
                self._stop_helping(*content)
            elif kind == 'state' and running is not None:
                helper.held, running.fraction = content
            elif kind == 'memory':
                running.need, helper.held = content
                running.waits = True
                self._largest_need = max(self._largest_need, running.need)
            elif kind == 'done':
                sent, = content
                self._finished(helper, sent)
                self._helper_cases += 1
                self._helper_seconds += sum(item.seconds for item in sent.passes)
            if kind != 'state':
                self._schedule()

    def _finished(self, helper, sent):
        self._running.pop(sent.index, None)
        self._done[sent.index] = sent
        helper.index = None

    def _on_end(self, helper, code, tail, unread):
        """A helper process has ended: by itself (no open case), or it died in its case, which then has failed."""
        with self._state:
            self._helpers.remove(helper)
            if self._closing:
                return
            stop_process(helper.process)   # takes it off the list of children to end
            if helper.index is not None:
                running = self._running[helper.index]
                failure = _RunFailure(unread, '', False) if unread else _death(code, tail, running.need, self._total)
                self._alone = self._alone or failure.memory_shortage is not None
                self._finished(helper, SentCase(helper.index, None, None, failure, True, 1, []))
            elif not helper.ready:
                self._failed_starts += 1
                if not self._stopped and (self._failed_starts > 2 or not any(other.ready for other in self._helpers)):
                    self._stop_helping(f'a helper process ended before its first case (exit code {code}): {tail}')
            self._schedule()


def _death(code, tail, need, total):
    """_RunFailure of a case whose process was ended from outside or crashed."""
    if code == -9:   # nobody else sends it: the system, which takes the memory back
        needs = '' if need is None else f' (counted for it {format_bytes(need)})'
        return _RunFailure(f'the system ended the process of this case, most likely because the memory ran out{needs}; '
                           'the cases after it ran one at a time', '', False, None,
                           MemoryShortage(HOST, need, host_memory.available_bytes(), total or None))
    how = f'signal {-code}' if code < 0 else f'exit code {code}'
    return _RunFailure(f'the process of this case crashed ({how})' + (f': {tail.splitlines()[-1]}' if tail else ''),
                       tail, False)


def counted_bytes(spec, estimates) -> int:
    """Host memory [bytes] that a build and its run take by the counted estimate; 0 where there is none (the build then
    fails with the reason)."""
    return 0 if estimates.memory is None else int(backend_memory(spec, estimates.memory).host)
