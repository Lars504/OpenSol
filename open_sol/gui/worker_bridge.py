"""Qt adapter of model.worker.BackendWorker: a 30 ms timer drains its events and latest-value slots (progress, live
output, GPU memory) and re-emits them as GUI-thread signals. The job rules (tracking, generations, pause / stop, the
bridge state, call callbacks) are app_state.worker_jobs.WorkerJobs, shared with the browser GUI's WorkerPump."""
import sys

from PySide6 import QtCore

from ..app_state.worker_jobs import WorkerJobs
from ..model.worker import BackendWorker

POLL_INTERVAL_MS = 30


class WorkerBridge(QtCore.QObject, WorkerJobs):
    """GUI-thread facade of the backend worker: submits jobs and calls (WorkerJobs), re-emits every worker event as a
    signal and keeps the worker's DeviceInfo and newest MemoryStatus (CPU dataclasses; the GUI thread never queries
    the GPU). on_error of call() gets the failure's message text."""

    built = QtCore.Signal(object)             # BuildSummary
    build_failed = QtCore.Signal(object)      # BuildFailed
    progress = QtCore.Signal(object)          # Progress
    live_frame = QtCore.Signal(object)        # FieldData
    live_results = QtCore.Signal(object)      # {(physics, feature): timeseries dict}
    log = QtCore.Signal(str, str)             # level, message
    study_started = QtCore.Signal()
    study_finished = QtCore.Signal(object)    # StudyFinished
    study_failed = QtCore.Signal(str, str)    # message, traceback
    sweep_step = QtCore.Signal(object)        # SweepStep
    sweep_value_done = QtCore.Signal(object)  # SweepValueDone
    busy_changed = QtCore.Signal(bool)
    paused_changed = QtCore.Signal(bool)
    task_failed = QtCore.Signal(str)          # failure of a call() without on_error (message + traceback)
    device_info = QtCore.Signal(object)       # DeviceInfo, once at worker start-up
    memory_status = QtCore.Signal(object)     # MemoryStatus, after every job and about 1 Hz during a study
    iterations_changed = QtCore.Signal(object, object)   # run, version of the worker's iteration log (no Qt view yet)

    def __init__(self, worker=None):
        QtCore.QObject.__init__(self)
        self._setup_jobs(worker if worker is not None else BackendWorker())
        self._polling = False                 # a handler running a nested event loop must not re-enter _poll
        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(POLL_INTERVAL_MS)
        self._poll_timer.timeout.connect(self._poll)
        self._poll_timer.start()

    def shutdown(self, timeout=2.0) -> bool:
        """Stop polling and the worker thread; True when the thread stopped within `timeout` seconds."""
        self._poll_timer.stop()
        return self._worker.shutdown(timeout)

    # ---- polling ----
    def _poll(self):
        """Timer slot; skipped while a previous poll is still dispatching (a handler ran a nested event loop)."""
        if self._polling:
            return
        self._polling = True
        try:
            self._deliver_events()
        finally:
            self._polling = False

    # ---- WorkerJobs hooks: signals ----
    def _delivery_stopped(self) -> bool:
        return not self._poll_timer.isActive()

    def _invoke(self, callback, argument):
        """Call a GUI callback; an exception goes to sys.excepthook so the remaining events are still delivered."""
        try:
            callback(argument)
        except Exception:
            sys.excepthook(*sys.exc_info())

    def _error_argument(self, event):
        return event.message

    def _emit_state(self, busy_changed, paused_changed):
        if busy_changed:
            self.busy_changed.emit(self.busy)
        if paused_changed:
            self.paused_changed.emit(self._paused)

    def _emit_log(self, level, message):
        self.log.emit(level, message)

    def _emit_progress(self, progress):
        self.progress.emit(progress)

    def _emit_live_frame(self, field):
        self.live_frame.emit(field)

    def _emit_live_results(self, results):
        self.live_results.emit(results)

    def _emit_memory(self, status):
        self.memory_status.emit(status)

    def _emit_built(self, event):
        self.built.emit(event.summary)

    def _emit_build_failed(self, event):
        self.build_failed.emit(event)

    def _emit_study_started(self):
        self.study_started.emit()

    def _emit_study_finished(self, event):
        self.study_finished.emit(event)

    def _emit_study_failed(self, event):
        self.study_failed.emit(str(event.message), str(event.traceback or ''))

    def _emit_sweep_step(self, event):
        self.sweep_step.emit(event)

    def _emit_sweep_value_done(self, event):
        self.sweep_value_done.emit(event)

    def _emit_device(self, event):
        self.device_info.emit(event)

    def _emit_iterations(self, run, version):
        self.iterations_changed.emit(run, version)

    def _emit_task_failed(self, event):
        self.task_failed.emit(f'{event.message}\n{event.traceback}' if event.traceback else event.message)
