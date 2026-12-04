"""Qt-free port of gui.worker_bridge.WorkerBridge for the web server: a pump thread drains BackendWorker events and
latest-value slots (progress, live output, GPU memory) every 30 ms and publishes them as SSE events. Job tracking,
generations and the order rules are WorkerBridge's (keep the two in step); every poll and every public call holds the
server lock, so the pump, the document and the request threads never interleave."""
import contextlib
import queue
import sys
import threading
import traceback
from collections import deque
from dataclasses import dataclass

from ..model.study import (BuildFailed, Built, LogEvent, StudyFailed, StudyFinished, StudyStarted, SweepStep,
                           SweepValueDone)
from ..model.worker import BackendWorker, DeviceInfo, TaskFailed, TaskResult
from .jsonify import field_payload

POLL_INTERVAL_S = 0.030
MAX_EVENTS_PER_POLL = 500
# event that ends a submitted job of each kind (a run job also emits Built / BuildFailed on its way)
_JOB_END_EVENTS = {'build': (Built, BuildFailed), 'run': (StudyFinished, StudyFailed)}


@dataclass
class _Job:
    kind: str                # 'build' | 'run'
    spec: object             # copy of the submitted ModelSpec (results_spec once built)
    generation: int          # pump generation at submission (advance_generation)
    started: bool = False    # run job: StudyStarted seen (pause is honoured from then on)


class WorkerPump:
    """Owns the process's BackendWorker. publish(type, payload) must not block (the SSE hub queues); hooks:
    on_memory(MemoryStatus) (the document's memory budget), report(message, traceback) for failures."""

    def __init__(self, lock, publish, arrays, on_memory=None, report=None, worker=None):
        self._lock = lock
        self._publish = publish
        self._arrays = arrays
        self._on_memory = on_memory
        self._report = report
        self._worker = worker if worker is not None else BackendWorker()
        self._jobs = deque()                  # submitted build/run jobs not yet ended, in worker order
        self._paused = False
        self._callbacks = {}                  # task id -> (on_result, on_error, generation or None = keep)
        self.results_spec = None              # copy of the spec the worker session was built from
        self.last_build_summary = None
        self.last_study_summary = None
        self._session_serial = None
        self.device = None                    # DeviceInfo, None until reported
        self.last_memory_status = None
        self.generation = 0                   # bumped by advance_generation (document replaced)
        self._event_generation = 0
        self._event_handlers = {
            Built: self._on_built, BuildFailed: self._on_build_failed, StudyStarted: self._on_study_started,
            StudyFinished: self._on_study_finished, StudyFailed: self._on_study_failed, LogEvent: self._on_log,
            SweepStep: self._on_sweep_step, SweepValueDone: self._on_sweep_value_done,
            TaskResult: self._on_task_result, TaskFailed: self._on_task_failed, DeviceInfo: self._on_device_info,
        }
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._pump, name='open_sol-web-pump', daemon=True)
        self._thread.start()

    # ---- state ----
    @property
    def busy(self) -> bool:
        return bool(self._jobs)

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def event_is_current(self) -> bool:
        return self._event_generation == self.generation

    def run_state(self) -> dict:
        return {'built': self.results_spec is not None, 'running': self.busy, 'paused': self._paused,
                'job': self._jobs[0].kind if self._jobs else None}

    def advance_generation(self):
        """Document replaced: queued / running jobs keep running, their events go out with current = False."""
        self.generation += 1

    # ---- jobs and study control (callers hold the lock) ----
    def build(self, spec):
        self._worker.build(spec)
        self._submit(_Job('build', spec.copy(), self.generation))

    def run(self, spec):
        self._worker.run(spec)
        self._submit(_Job('run', spec.copy(), self.generation))

    def pause(self):
        if self._paused:
            return
        job = self._jobs[0] if self._jobs else None
        if job is None or job.kind != 'run' or not job.started:
            self._publish('log', {'level': 'info', 'message': 'Pause applies once a study is running (not while '
                                                              'building)'})
            return
        with self._state_events():
            self._worker.pause()
            self._paused = True

    def resume(self):
        if not self._paused:
            return
        with self._state_events():
            self._worker.resume()
            self._paused = False

    def stop(self):
        with self._state_events():
            if not self._worker.cancel() and self._jobs and self._jobs[0].kind == 'build':
                self._publish('log', {'level': 'info', 'message': 'A build cannot be cancelled; it runs to '
                                                                  'completion'})
            if self._paused:
                self._worker.resume()
                self._paused = False

    def set_live_field(self, physics, component, max_pixels=250_000):
        self._worker.set_live_field(physics, component, max_pixels)

    def call(self, fn, on_result=None, on_error=None, keep_if_replaced=False) -> int:
        """fn(session) on the worker; on_result(value) / on_error(TaskFailed) run on the pump thread under the lock
        (dropped after an advance_generation unless keep_if_replaced); without on_error a failure becomes an `error`
        event."""
        task_id = self._worker.call(fn, session_serial=self._session_serial)
        self._callbacks[task_id] = (on_result, on_error, None if keep_if_replaced else self.generation)
        return task_id

    def call_without_session(self, fn, on_result=None, on_error=None, keep_if_replaced=False) -> int:
        task_id = self._worker.call(fn, needs_session=False)
        self._callbacks[task_id] = (on_result, on_error, None if keep_if_replaced else self.generation)
        return task_id

    def shutdown(self, timeout=2.0) -> bool:
        self._stopped.set()
        self._thread.join(timeout)
        return self._worker.shutdown(timeout)

    # ---- pump thread ----
    def _pump(self):
        while not self._stopped.wait(POLL_INTERVAL_S):
            with self._lock:
                if self._stopped.is_set():
                    return
                try:
                    self._deliver_events()
                except Exception:              # a bug here must not stop the pump for good
                    self._report_exception()

    def _deliver_events(self):
        """WorkerBridge._deliver_events: the latest-value slots go out just before the event ending the only tracked
        job (no later job can have set them), else after the batch."""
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
                self._invoke(self._emit_latest, latest)
                latest = None
            self._invoke(self._dispatch, event)   # a raising handler must not drop the rest of the batch
            if self._stopped.is_set():
                return
        if latest:
            self._invoke(self._emit_latest, latest)
        if worker_idle and drained:
            self._retire_unended_jobs(jobs_before)

    def _emit_latest(self, latest):
        if self._jobs:
            self._event_generation = self._jobs[0].generation
        current = self.event_is_current
        progress = latest.get('progress')
        if progress is not None:
            self._publish('progress', _with_current(progress, current))
        frame = latest.get('live_frame')
        if frame is not None:
            payload = field_payload(frame.field, self._arrays)
            payload['current'] = current
            self._publish('live_frame', payload)
        results = latest.get('live_results')
        if results is not None:
            self._publish('live_results', {'results': results.results, 'current': current})
        status = latest.get('memory')
        if status is not None:
            self.last_memory_status = status
            if self._on_memory is not None:
                self._on_memory(status)
            self._publish('memory', status)

    def _dispatch(self, event):
        handler = self._event_handlers.get(type(event))
        if handler is None:
            self._publish('log', {'level': 'error',
                                  'message': f'unexpected worker event {type(event).__name__}: {event!r}'})
            return
        if self._jobs:
            self._event_generation = self._jobs[0].generation
        handler(event)

    def _submit(self, job):
        with self._state_events():
            self._jobs.append(job)

    def _ends_current_job(self, event) -> bool:
        return bool(self._jobs) and isinstance(event, _JOB_END_EVENTS[self._jobs[0].kind])

    def _end_job_on(self, event):
        if self._ends_current_job(event):
            job = self._jobs.popleft()
            if job.kind == 'run' and self._paused:
                self._worker.resume()
                self._paused = False

    def _retire_unended_jobs(self, jobs_before):
        unended = [job for job in self._jobs if any(job is old_job for old_job in jobs_before)]
        if not unended:
            return
        with self._state_events():
            self._jobs = deque(job for job in self._jobs if all(job is not old_job for old_job in unended))
            self._paused = False
        self._publish('log', {'level': 'error',
                              'message': 'The backend went idle without a final event for the '
                                         f'{", ".join(job.kind for job in unended)} job; its results may be missing'})

    @contextlib.contextmanager
    def _state_events(self):
        """Publish run_state after the block when it changed busy / paused."""
        before = (self.busy, self._paused)
        try:
            yield
        finally:
            if (self.busy, self._paused) != before:
                self._publish('run_state', self.run_state())

    # ---- event handlers ----
    def _on_built(self, event):
        self.results_spec = self._jobs[0].spec if self._jobs else None
        self._session_serial = event.session_serial
        self.last_build_summary, self.last_study_summary = event.summary, None
        with self._state_events():
            self._end_job_on(event)
            self._publish('built', {'summary': event.summary, 'current': self.event_is_current})

    def _on_build_failed(self, event):
        self.results_spec = None
        self.last_study_summary = None
        with self._state_events():
            self._end_job_on(event)
            self._publish('build_failed', {
                'error': str(event.message), 'traceback': str(event.traceback or ''),
                'issues': [{'path': list(issue.path), 'severity': issue.level, 'message': issue.message}
                           for issue in event.issues],
                'out_of_memory': event.out_of_memory, 'build_memory': event.build_memory,
                'current': self.event_is_current})

    def _on_study_started(self, event):
        if self._jobs and self._jobs[0].kind == 'run':
            self._jobs[0].started = True
        self._publish('study_started', {'current': self.event_is_current})

    def _on_study_finished(self, event):
        if not (event.summary or {}).get('session_live', True):
            self.results_spec = None
        self.last_study_summary = event.summary if self.results_spec is not None else None
        with self._state_events():
            self._end_job_on(event)
            self._publish('study_finished', {'summary': event.summary, 'current': self.event_is_current})

    def _on_study_failed(self, event):
        if not event.session_live:
            self.results_spec = None
        self.last_study_summary = None
        with self._state_events():
            self._end_job_on(event)
            self._publish('study_failed', {'error': str(event.message), 'traceback': str(event.traceback or ''),
                                           'out_of_memory': event.out_of_memory, 'session_live': event.session_live,
                                           'build_memory': event.build_memory, 'current': self.event_is_current})

    def _on_log(self, event):
        self._publish('log', {'level': str(event.level), 'message': str(event.message)})

    def _on_sweep_step(self, event):
        self._publish('sweep_step', _with_current(event, self.event_is_current))

    def _on_sweep_value_done(self, event):
        self._publish('sweep_value_done', _with_current(event, self.event_is_current))

    def _on_device_info(self, event):
        self.device = event
        self._publish('device', event)

    def _on_task_result(self, event):
        on_result, _, generation = self._callbacks.pop(event.task_id, (None, None, None))
        if on_result is not None and generation in (None, self.generation):
            self._invoke(on_result, event.value)

    def _on_task_failed(self, event):
        _, on_error, generation = self._callbacks.pop(event.task_id, (None, None, None))
        if generation not in (None, self.generation):
            return
        if on_error is not None:
            self._invoke(on_error, event)     # TaskFailed (message, traceback): unlike WorkerBridge, not the text
        elif self._report is not None:
            self._report(event.message, event.traceback or '')

    # ---- failures ----
    def _invoke(self, callback, argument):
        """Call a handler; an exception is reported (stderr + `error` event) and the remaining events still go out."""
        try:
            callback(argument)
        except Exception:
            self._report_exception()

    def _report_exception(self):
        exc_type, exc, _ = sys.exc_info()
        text = traceback.format_exc()
        if self._report is not None:
            self._report(f'{exc_type.__name__}: {exc}', text)
        else:
            sys.stderr.write(text)


def _with_current(event, current) -> dict:
    """Event dataclass as a dict of its fields (shallow) plus current."""
    payload = {name: getattr(event, name) for name in event.__dataclass_fields__}
    payload['current'] = current
    return payload
