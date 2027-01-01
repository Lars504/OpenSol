"""Progress lines of a long build: BuildProgress says in the build's log which step it is at, for how long, and how far
where the step reports it (`report`), whenever a step takes long or nothing was logged for a while. A build whose steps
are short logs nothing of its own."""
import threading
import time

LONG_STEP_SECONDS = 5.0    # a step that runs this long gets its first line, and one when it is done
QUIET_SECONDS = 10.0       # .. then a line whenever nothing was logged for this long
_LOOK_SECONDS = 1.0        # between two looks of the watching thread


class BuildProgress:
    """Context of one build on the thread that computes it. log(level, message) passes on to the build's callback; the
    lines of a silent step come from a watching thread (a mesher or a factorisation cannot report), never two calls at
    once. The watching thread touches no array and no GPU."""

    def __init__(self, log, clock=time.perf_counter):
        self._callback, self._clock = log, clock
        self._lock = threading.RLock()      # reentrant: a callback may log
        self._stopped = threading.Event()
        self._told = self._started = clock()
        self._step = self._fraction = None
        self._announced = False             # the current step has a line
        self._thread = threading.Thread(target=self._watch, name='open_sol build progress', daemon=True)

    def __enter__(self):
        self._previous, _ACTIVE.progress = _ACTIVE.progress, self
        self._thread.start()
        return self

    def __exit__(self, *_exception):
        _ACTIVE.progress = self._previous
        self._stopped.set()
        self._thread.join()
        self._thread = None   # it knows this object: a cycle that would keep the log's callback

    def log(self, level, message):
        with self._lock:
            self._told = self._clock()
            self._callback(level, message)

    def begin(self, step):
        """The build is now at `step` (None: between two of them); the end of a step with lines is a line too."""
        with self._lock:
            if self._announced and self._step is not None:
                self.log('info', f'Building: {self._step} done in {self._clock() - self._started:.0f} s')
            self._step, self._fraction, self._announced, self._started = step, None, False, self._clock()

    def report(self, fraction):
        """Done share (0 .. 1) of the current step."""
        self._fraction = fraction

    def look(self):
        """Log the line that is due, if any."""
        with self._lock:
            now = self._clock()
            spent = now - self._started
            if now - self._told < QUIET_SECONDS and (self._announced or spent < LONG_STEP_SECONDS):
                return
            self._announced = True
            share = '' if self._fraction is None else f'{100.0 * self._fraction:.0f} %, '
            self.log('info', f"Building: {self._step or 'between two steps'}, {share}{spent:.0f} s so far")

    def _watch(self):
        while not self._stopped.wait(_LOOK_SECONDS):
            self.look()


class _Active(threading.local):
    progress = None


_ACTIVE = _Active()


def report(fraction) -> None:
    """Done share (0 .. 1) of the step that the build of this thread is at; nothing outside a build."""
    if _ACTIVE.progress is not None:
        _ACTIVE.progress.report(fraction)
