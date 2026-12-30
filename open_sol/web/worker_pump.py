"""The browser GUI's adapter of model.worker.BackendWorker: a pump thread drains its events and latest-value slots
(progress, live output, GPU memory) every 30 ms and publishes them as SSE events. The job rules (tracking,
generations, pause / stop, the bridge state, call callbacks, latest-value order) are app_state.worker_jobs.WorkerJobs,
shared with the Qt GUI's WorkerBridge; every poll and every public call holds the server lock, so the pump, the
document and the request threads never interleave."""
import sys
import threading
import traceback

from ..app_state.worker_jobs import WorkerJobs
from ..model.worker import BackendWorker
from .jsonify import field_payload

POLL_INTERVAL_S = 0.030


class WorkerPump(WorkerJobs):
    """Owns the process's BackendWorker. publish(type, payload) must not block (the SSE hub queues); hooks:
    on_memory(MemoryStatus) (the document's memory budget), report(message, traceback) for failures. on_error of
    call() gets the TaskFailed (message, traceback); without on_error a failure is reported (an `error` event)."""

    def __init__(self, lock, publish, arrays, on_memory=None, report=None, worker=None):
        self._lock = lock
        self._publish = publish
        self._arrays = arrays
        self._on_memory = on_memory
        self._report = report
        self._setup_jobs(worker if worker is not None else BackendWorker())
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._pump, name='open_sol-web-pump', daemon=True)
        self._thread.start()

    def run_state(self) -> dict:
        return {'built': self.results_spec is not None and not self.results_stale, 'running': self.busy,
                'paused': self._paused,
                'job': self.job_kind}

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

    # ---- WorkerJobs hooks: SSE events (event payloads carry `current`) ----
    def _delivery_stopped(self) -> bool:
        return self._stopped.is_set()

    def _invoke(self, callback, argument):
        """Call a handler; an exception is reported (stderr + `error` event) and the remaining events still go out."""
        try:
            callback(argument)
        except Exception:
            self._report_exception()

    def _error_argument(self, event):
        return event

    def _emit_state(self, busy_changed, paused_changed):
        self._publish('run_state', self.run_state())

    def _emit_log(self, level, message):
        self._publish('log', {'level': level, 'message': message})

    def _emit_progress(self, progress):
        self._publish('progress', _with_current(progress, self.event_is_current))

    def _emit_live_frame(self, field):
        payload = field_payload(field, self._arrays)
        payload['current'] = self.event_is_current
        self._publish('live_frame', payload)

    def _emit_live_results(self, results):
        self._publish('live_results', {'results': results, 'current': self.event_is_current})

    def _emit_memory(self, status):
        if self._on_memory is not None:
            self._on_memory(status)
        self._publish('memory', status)

    def _emit_built(self, event):
        self._publish('built', {'summary': event.summary, 'current': self.event_is_current})

    def _emit_build_failed(self, event):
        self._publish('build_failed', {
            'error': str(event.message), 'traceback': str(event.traceback or ''),
            'issues': [{'path': list(issue.path), 'severity': issue.level, 'message': issue.message}
                       for issue in event.issues],
            'out_of_memory': event.out_of_memory, 'build_memory': event.build_memory,
            'current': self.event_is_current})

    def _emit_study_started(self):
        self._publish('study_started', {'current': self.event_is_current})

    def _emit_study_finished(self, event):
        self._publish('study_finished', {'summary': event.summary, 'current': self.event_is_current})

    def _emit_study_failed(self, event):
        self._publish('study_failed', {'error': str(event.message), 'traceback': str(event.traceback or ''),
                                       'out_of_memory': event.out_of_memory, 'session_live': event.session_live,
                                       'build_memory': event.build_memory, 'current': self.event_is_current})

    def _emit_sweep_step(self, event):
        self._publish('sweep_step', _with_current(event, self.event_is_current))

    def _emit_sweep_value_done(self, event):
        self._publish('sweep_value_done', _with_current(event, self.event_is_current))

    def _emit_device(self, event):
        self._publish('device', event)

    def _emit_iterations(self, run, version):
        # a change notice only: the page reads GET /api/iterations (iterations_api) while its view is shown
        self._publish('iterations', {'run': run, 'version': version, 'current': self.iterations_current})

    def _emit_run_history(self):
        self._publish('run_history', {})

    def _emit_task_failed(self, event):
        if self._report is not None:
            self._report(event.message, event.traceback or '')
        else:
            sys.stderr.write(f'{event.message}\n{event.traceback or ""}\n')

    # ---- failures ----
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
