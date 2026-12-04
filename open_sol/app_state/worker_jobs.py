"""Job rules both GUIs share over model.worker.BackendWorker (gui.worker_bridge.WorkerBridge: a Qt timer;
web.worker_pump.WorkerPump: a pump thread): job tracking (busy until a job's final event), generations (a replaced
document's jobs keep running, their events stop being current), pause / stop rules, the bridge state (results_spec,
last_build_summary, last_study_summary, device, last_memory_status), call callbacks and the latest-value order of one
drain. A front end mixes WorkerJobs in, calls `_setup_jobs(worker)` once and `_deliver_events()` from its poll, and
implements the `_on_*` / `_emit_*` hooks below (how it shows an event); it never reimplements a rule here."""
import contextlib
import queue
from collections import deque
from dataclasses import dataclass

from ..model.study import (BuildFailed, Built, LogEvent, StudyFailed, StudyFinished, StudyStarted, SweepStep,
                           SweepValueDone)
from ..model.worker import DeviceInfo, TaskFailed, TaskResult

MAX_EVENTS_PER_POLL = 500
# event that ends a submitted job of each kind (a run job also emits Built / BuildFailed on its way)
_JOB_END_EVENTS = {'build': (Built, BuildFailed), 'run': (StudyFinished, StudyFailed)}
PAUSE_NOT_RUNNING = 'Pause applies once a study is running (not while building)'
BUILD_NOT_CANCELLABLE = 'A build cannot be cancelled; it runs to completion'


@dataclass
class Job:
    kind: str                # 'build' | 'run'
    spec: object             # copy of the submitted ModelSpec (results_spec once built)
    generation: int          # generation at submission (advance_generation)
    started: bool = False    # run job: StudyStarted seen (pause is honoured from then on)


class WorkerJobs:
    """Mixin (no __init__: a Qt front end is also a QObject) holding the worker and every job rule. Hooks the front end
    implements (all run on its delivering thread, in event order):
      _emit_state(busy_changed, paused_changed)   after a change of busy / paused
      _emit_log(level, message)                   a log line (worker LogEvents and the rules' own notes)
      _emit_progress(progress), _emit_live_frame(field), _emit_live_results(results), _emit_memory(status)
      _emit_built(event), _emit_build_failed(event), _emit_study_started(), _emit_study_finished(event),
      _emit_study_failed(event), _emit_sweep_step(event), _emit_sweep_value_done(event), _emit_device(event)
      _emit_task_failed(event)                    a failed call() without on_error (TaskFailed)
      _error_argument(event) -> what on_error gets for a TaskFailed
      _invoke(callback, argument)                 call a handler; an exception is reported, the batch goes on
      _delivery_stopped() -> True once shut down (no further events of the drained batch)"""

    def _setup_jobs(self, worker):
        self._worker = worker
        self._jobs = deque()                  # submitted build/run jobs not yet ended, in worker order
        self._paused = False
        self._callbacks = {}                  # task id -> (on_result, on_error, generation or None = keep)
        self.results_spec = None              # copy of the spec the worker session was built from
        self.last_build_summary = None        # BuildSummary of that session (Built)
        self.last_study_summary = None        # StudyFinished.summary of its last study (None: built only / failed)
        self._session_serial = None           # Built.session_serial of the session the views show (kept on failure)
        self.device = None                    # DeviceInfo of the worker's GPU, None until reported
        self.last_memory_status = None        # newest MemoryStatus, None until reported
        self.generation = 0                   # bumped by advance_generation (document replaced)
        self._results_generation = 0          # generation of the job that built results_spec (results_stale)
        self._event_generation = 0            # generation of the job whose events / live values go out
        self._event_handlers = {
            Built: self._on_built, BuildFailed: self._on_build_failed, StudyStarted: self._on_study_started,
            StudyFinished: self._on_study_finished, StudyFailed: self._on_study_failed,
            LogEvent: lambda event: self._emit_log(str(event.level), str(event.message)),
            SweepStep: lambda event: self._emit_sweep_step(event),
            SweepValueDone: lambda event: self._emit_sweep_value_done(event),
            TaskResult: self._on_task_result, TaskFailed: self._on_task_failed, DeviceInfo: self._on_device_info,
        }

    # ---- state ----
    @property
    def busy(self) -> bool:
        """True from build()/run() until that job's final event (Built/BuildFailed, StudyFinished/StudyFailed) or
        until the worker goes idle without one."""
        return bool(self._jobs)

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def job_kind(self):
        """Kind of the oldest unended job ('build' | 'run'), None when idle."""
        return self._jobs[0].kind if self._jobs else None

    @property
    def event_is_current(self) -> bool:
        """False while delivering events / live values of a job submitted before the last advance_generation."""
        return self._event_generation == self.generation

    @property
    def results_stale(self) -> bool:
        """True while the last build (its summary; results_spec, when its session is still open) was of a document
        replaced since (its job's generation is not the current one), also a replaced model's job built after the
        replace or a closed session's kept summary: the views show no results then (gui ResultsPanel drops its summary
        on replace)."""
        return self.last_build_summary is not None and self._results_generation != self.generation

    def advance_generation(self):
        """Document replaced: jobs still queued or running keep running, but their events stop being current; the
        live-field request (the old model's physics) goes back to the default."""
        self.generation += 1
        self._worker.clear_live_field()

    # ---- jobs and study control ----
    def build(self, spec):
        """Queue a build of spec (copied here); results_spec becomes that copy once it is built."""
        self._worker.build(spec)
        self._submit(Job('build', spec.copy(), self.generation))

    def run(self, spec):
        """Queue a study run of spec (copied here; it rebuilds first)."""
        self._worker.run(spec)
        self._submit(Job('run', spec.copy(), self.generation))

    def pause(self):
        """Pause the running study at its next checkpoint (logged and ignored before its StudyStarted)."""
        if self._paused:
            return
        job = self._jobs[0] if self._jobs else None
        if job is None or job.kind != 'run' or not job.started:
            self._emit_log('info', PAUSE_NOT_RUNNING)
            return
        with self._state_change():
            self._worker.pause()
            self._paused = True

    def resume(self):
        """Continue a paused study."""
        if not self._paused:
            return
        with self._state_change():
            self._worker.resume()
            self._paused = False

    def stop(self):
        """Cancel the running or queued study (it ends with status 'cancelled'); a build is logged as not cancellable.
        Queued jobs still run to their final events."""
        with self._state_change():
            if not self._worker.cancel() and self._jobs and self._jobs[0].kind == 'build':
                self._emit_log('info', BUILD_NOT_CANCELLABLE)
            if self._paused:
                self._worker.resume()
                self._paused = False

    def set_live_field(self, physics, component, max_pixels=250_000):
        """Field streamed as live frames while a study runs."""
        self._worker.set_live_field(physics, component, max_pixels)

    def call(self, fn, on_result=None, on_error=None, keep_if_replaced=False) -> int:
        """Run fn(session) on the worker; on_result(value) / on_error(_error_argument(TaskFailed)) run later on the
        delivering thread, both dropped when the document was replaced meanwhile (advance_generation) unless
        keep_if_replaced (e.g. Save run of the session it captured). A session built after the last delivered Built is
        refused (on_error). Returns the task id."""
        task_id = self._worker.call(fn, session_serial=self._session_serial)
        self._callbacks[task_id] = (on_result, on_error, None if keep_if_replaced else self.generation)
        return task_id

    def call_without_session(self, fn, on_result=None, on_error=None, keep_if_replaced=False) -> int:
        """Run fn() (host work, no session: e.g. a triangle mesh preview) on the worker, between jobs or at study
        checkpoints; callbacks as call(). Returns the task id."""
        task_id = self._worker.call(fn, needs_session=False)
        self._callbacks[task_id] = (on_result, on_error, None if keep_if_replaced else self.generation)
        return task_id

    # ---- delivery (the front end's poll) ----
    def _deliver_events(self):
        """Deliver queued events in order; the latest-value slots go out just before the event ending the only
        tracked job (no later job can have set them), else after the batch."""
        worker_idle = not self._worker.busy   # read first: an idle worker has queued every final event already
        jobs_before = list(self._jobs)
        events, drained = [], False
        while not drained and len(events) < MAX_EVENTS_PER_POLL:
            try:
                events.append(self._worker.events.get_nowait())
            except queue.Empty:
                drained = True
        latest = self._worker.take_latest()
        for event in events:
            if latest and len(self._jobs) == 1 and self._ends_current_job(event):
                self._invoke(self._deliver_latest, latest)
                latest = None
            self._invoke(self._dispatch, event)   # a raising handler must not drop the rest of the drained batch
            if self._delivery_stopped():
                return                        # shut down by a handler: nothing further
        if latest:
            self._invoke(self._deliver_latest, latest)
        if worker_idle and drained:
            self._retire_unended_jobs(jobs_before)

    def _deliver_latest(self, latest):
        if self._jobs:                        # else the last dispatched job's generation
            self._event_generation = self._jobs[0].generation
        progress = latest.get('progress')
        if progress is not None:
            self._emit_progress(progress)
        frame = latest.get('live_frame')
        if frame is not None:
            self._emit_live_frame(frame.field)
        results = latest.get('live_results')
        if results is not None:
            self._emit_live_results(results.results)
        status = latest.get('memory')
        if status is not None:
            self.last_memory_status = status
            self._emit_memory(status)

    def _dispatch(self, event):
        handler = self._event_handlers.get(type(event))
        if handler is None:
            self._emit_log('error', f'unexpected worker event {type(event).__name__}: {event!r}')
            return
        if self._jobs:                        # job events belong to the oldest unended job (worker order)
            self._event_generation = self._jobs[0].generation
        handler(event)

    def _submit(self, job):
        with self._state_change():
            self._jobs.append(job)

    def _ends_current_job(self, event) -> bool:
        return bool(self._jobs) and isinstance(event, _JOB_END_EVENTS[self._jobs[0].kind])

    def _end_job_on(self, event):
        """Retire the oldest job when `event` ends it; a finished run releases the pause, also a pause that reached
        the next queued run in the worker (it was sent after this run had already ended there)."""
        if self._ends_current_job(event):
            job = self._jobs.popleft()
            if job.kind == 'run' and self._paused:
                self._worker.resume()
                self._paused = False

    def _retire_unended_jobs(self, jobs_before):
        """Forget jobs of `jobs_before` the idle worker ended without a final event (a worker contract violation,
        logged as an error) so busy cannot stay True for good."""
        unended = [job for job in self._jobs if any(job is old_job for old_job in jobs_before)]
        if not unended:
            return
        with self._state_change():
            self._jobs = deque(job for job in self._jobs if all(job is not old_job for old_job in unended))
            self._paused = False              # jobs left were submitted during this poll: none has started
        self._emit_log('error', 'The backend went idle without a final event for the '
                                f'{", ".join(job.kind for job in unended)} job; its results may be missing')

    @contextlib.contextmanager
    def _state_change(self):
        """_emit_state after the block when it changed busy / paused."""
        was_busy, was_paused = self.busy, self._paused
        try:
            yield
        finally:
            if (self.busy, self._paused) != (was_busy, was_paused):
                self._emit_state(self.busy != was_busy, self._paused != was_paused)

    # ---- event rules ----
    def _on_built(self, event):
        self.results_spec = self._jobs[0].spec if self._jobs else None
        self._results_generation = self._jobs[0].generation if self._jobs else self.generation
        self._session_serial = event.session_serial
        self.last_build_summary, self.last_study_summary = event.summary, None
        with self._state_change():
            self._end_job_on(event)
            self._emit_built(event)

    def _on_build_failed(self, event):
        self.results_spec = None              # the worker dropped its session before building
        self.last_study_summary = None
        with self._state_change():
            self._end_job_on(event)
            self._emit_build_failed(event)

    def _on_study_started(self, event):
        if self._jobs and self._jobs[0].kind == 'run':
            self._jobs[0].started = True
        self._emit_study_started()

    def _on_study_finished(self, event):
        if not (event.summary or {}).get('session_live', True):
            self.results_spec = None          # a sweep's last value failed: the worker holds no session
        self.last_study_summary = event.summary if self.results_spec is not None else None
        with self._state_change():
            self._end_job_on(event)
            self._emit_study_finished(event)

    def _on_study_failed(self, event):
        if not event.session_live:
            self.results_spec = None          # closed (OOM) or never built / released: the worker holds no session
        self.last_study_summary = None
        with self._state_change():
            self._end_job_on(event)
            self._emit_study_failed(event)

    def _on_device_info(self, event):
        self.device = event
        self._emit_device(event)

    def _on_task_result(self, event):
        on_result, _, generation = self._callbacks.pop(event.task_id, (None, None, None))
        if on_result is not None and generation in (None, self.generation):
            self._invoke(on_result, event.value)

    def _on_task_failed(self, event):
        _, on_error, generation = self._callbacks.pop(event.task_id, (None, None, None))
        if generation not in (None, self.generation):
            return   # a call for a replaced document (call: keep_if_replaced False)
        if on_error is not None:
            self._invoke(on_error, self._error_argument(event))
        else:
            self._emit_task_failed(event)
