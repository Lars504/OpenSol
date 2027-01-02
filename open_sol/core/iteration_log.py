"""Active iteration log: per-iteration convergence values of the iterative solvers (residuals, update sizes, fixed-point
changes, objectives) recorded while a run computes, for the GUI's live Iterations plots and summary.json
'iteration_history'.

A log is active per thread (`activated(log)` / `recording()`); solvers fetch it once per solve
(`active_log()`, None when nothing records: one thread-local attribute read) and `add` host scalars at the points
where they already read a value back (a GPU loop records at its existing residual checks, never syncs for the log).
Values must be Python / numpy scalars: anything else (a cupy array, a 0-d array) raises TypeError. Memory is bounded
per stream: the curve of the solve in progress and of the previous solve (each at most MAX_POINTS: every other point
dropped when full, the first and the newest kept) and one row per solve (solve number, last x, last value; decimated
alike). A new solve of a stream starts when its x does not grow (x restarts at 0 or 1). Reads (`snapshot`) are
thread-safe: the GUI pump polls them from another thread."""
import contextlib
import threading
from dataclasses import dataclass

import numpy as np

MAX_POINTS = 2048          # kept points per curve (current / previous solve, per-solve rows)
SAVED_POINTS = 400         # points per curve in summary.json 'iteration_history'
MAX_STREAMS = 64           # streams per log: more is a key bug of a caller (a key per solve or per value)
# what x counts: iterations of a loop, steps of a pseudo-time march, or simulated time (s) of a stepping check
X_KINDS = ('iteration', 'step', 'time')


@dataclass(frozen=True)
class IterationStream:
    """What one recorded loop is: key (unique per log, e.g. 'heat/linear'), physics (instance name, '' = the study),
    task (what is iterated, plain words: 'solving the linear system A x = b'), method (its name, a side note:
    'conjugate gradients'), quantity (the recorded value, plain words with the formula: 'relative residual
    |b - A x| / |b|'), tolerance (the stop level drawn dashed, None or 0 = none), log_y (plot on a log axis), x_kind
    (X_KINDS), x_label (what one x unit is, '' = the x_kind: 'evaluation', 'lattice step'), solve_label (what one
    repeated loop is called: 'solve', 'bias step'), nested (a solve inside the loops that call it: the linear /
    eigen solver runtimes; listed after them)."""
    key: str
    physics: str
    task: str
    method: str
    quantity: str
    tolerance: float | None = None
    log_y: bool = True
    x_kind: str = 'iteration'
    x_label: str = ''
    solve_label: str = 'solve'
    nested: bool = False

    def __post_init__(self):
        if not self.key or not isinstance(self.key, str):
            raise ValueError(f'iteration stream key must be a non-empty string, got {self.key!r}')
        if self.x_kind not in X_KINDS:
            raise ValueError(f"iteration stream {self.key!r}: x_kind must be one of {', '.join(X_KINDS)}, "
                             f'got {self.x_kind!r}')
        if self.tolerance is not None and not (isinstance(self.tolerance, (int, float)) and self.tolerance >= 0.0):
            raise ValueError(f'iteration stream {self.key!r}: tolerance must be None or >= 0, got {self.tolerance!r}')

    def metadata(self) -> dict:
        return {'key': self.key, 'physics': self.physics, 'task': self.task, 'method': self.method,
                'quantity': self.quantity, 'tolerance': self.tolerance or None, 'log_y': self.log_y, 'x_kind': self.x_kind,
                'x_label': self.x_label or self.x_kind, 'solve_label': self.solve_label, 'nested': self.nested}


def _host_scalar(value, what, stream):
    """value as a Python float; TypeError for anything but a Python / numpy real scalar (a cupy array would sync)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f'iteration log {stream.key!r}: {what} must be a host scalar (Python or numpy float), got '
                        f'{type(value).__module__}.{type(value).__name__}: read it back where the loop already syncs')
    return float(value)


class _Decimated:
    """Rows of at most max_points: every stride-th row added is kept, halved (and the stride doubled) when full; the
    first row and the newest one (`latest`) are always in `rows()`."""
    __slots__ = ('_rows', '_stride', '_seen', '_latest', '_max')

    def __init__(self, max_points):
        self._rows, self._stride, self._seen, self._latest, self._max = [], 1, 0, None, max_points

    def add(self, row):
        if self._seen % self._stride == 0:
            self._rows.append(row)
            if len(self._rows) > self._max:
                self._rows = self._rows[::2]
                self._stride *= 2
        self._seen += 1
        self._latest = row

    @property
    def latest(self):
        return self._latest

    def __len__(self):
        return self._seen

    def rows(self) -> list:
        if self._latest is None or (self._rows and self._rows[-1] is self._latest):
            return list(self._rows)
        return [*self._rows, self._latest]


class _StreamRecord:
    """Kept values of one stream: the current and previous solve's (x, value) curves and one (solve, last x, last
    value) row per finished solve."""
    __slots__ = ('stream', 'solves', 'current', 'previous', 'per_solve', 'version')

    def __init__(self, stream):
        self.stream = stream
        self.solves = 0
        self.current = None
        self.previous = None
        self.per_solve = _Decimated(MAX_POINTS)
        self.version = 0

    def add(self, x, value):
        latest = self.current.latest if self.current is not None else None
        if latest is None or not x > latest[0]:   # a new solve (x restarted)
            if latest is not None:
                self.per_solve.add((self.solves, latest[0], latest[1]))
            self.previous = self.current
            self.current = _Decimated(MAX_POINTS)
            self.solves += 1
        self.current.add((x, value))
        self.version += 1

    def extend(self, later) -> None:
        """The solves of `later`, a record of the same stream, after those of this one."""
        self.per_solve.add((self.solves, *self.current.latest))
        for solve, x, value in later.per_solve.rows():
            self.per_solve.add((self.solves + solve, x, value))
        self.stream = later.stream
        self.previous = self.current if later.previous is None else later.previous
        self.current = later.current
        self.solves += later.solves
        self.version += later.version

    def snapshot(self, max_points=None) -> dict:
        record = self.stream.metadata()
        record['version'] = self.version
        record['solves'] = self.solves
        record['current'] = _curve(self.current, self.solves, max_points)
        record['previous'] = _curve(self.previous, self.solves - 1, max_points) if self.previous is not None else None
        rows = self.per_solve.rows()
        latest = self.current.latest
        rows.append((self.solves, latest[0], latest[1]))   # the solve in progress (or the last one)
        rows = _thinned(rows, max_points)
        record['per_solve'] = {'solve': [row[0] for row in rows], 'last_x': [row[1] for row in rows],
                               'final': [row[2] for row in rows]}
        return record


def _thinned(rows, max_points):
    """At most max_points rows evenly spread over rows, first and last kept (None: all)."""
    if max_points is None or len(rows) <= max_points:
        return rows
    picks = np.unique(np.linspace(0, len(rows) - 1, max_points).round().astype(np.int64))
    return [rows[index] for index in picks]


def _curve(decimated, solve, max_points) -> dict:
    rows = _thinned(decimated.rows(), max_points)
    return {'solve': solve, 'x': [row[0] for row in rows], 'y': [row[1] for row in rows]}


class IterationLog:
    """Recorded iteration values of one job (a GUI build / run, an api run), one record per stream key; `add` on the
    recording thread, `snapshot` / `version` from any thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self._streams = {}
        self.version = 0     # bumped by every add (and reset): a reader compares it to skip unchanged snapshots
        self.run = 0         # bumped by reset: the reader's 'new run' signal

    def reset(self):
        """Forget every stream (a new job)."""
        with self._lock:
            self._streams = {}
            self.run += 1
            self.version += 1

    def add(self, stream, x, value):
        """Record value at x (iteration number or time) of stream; host scalars only (TypeError otherwise)."""
        x = _host_scalar(x, 'x', stream)
        value = _host_scalar(value, 'the value', stream)
        with self._lock:
            record = self._streams.get(stream.key)
            if record is None:
                if len(self._streams) >= MAX_STREAMS:
                    raise RuntimeError(f'iteration log: more than {MAX_STREAMS} streams (new key {stream.key!r}): '
                                       'a stream key must name a loop, not one solve or value')
                record = self._streams[stream.key] = _StreamRecord(stream)
            elif record.stream != stream:   # e.g. a tolerance changed between solves: the newest metadata
                record.stream = stream
            record.add(x, value)
            self.version += 1

    def records(self) -> list:
        """The streams as `extend` of another log takes them, also from another process; this log must be done."""
        with self._lock:
            return list(self._streams.values())

    def extend(self, records) -> None:
        """Add the `records` of another log as if its loops had run after those of this one."""
        with self._lock:
            for record in records:
                mine = self._streams.get(record.stream.key)
                if mine is not None:
                    mine.extend(record)
                elif len(self._streams) < MAX_STREAMS:
                    self._streams[record.stream.key] = record
                else:
                    raise RuntimeError(f'iteration log: more than {MAX_STREAMS} streams ({record.stream.key!r})')
            self.version += 1

    def empty(self) -> bool:
        with self._lock:
            return not self._streams

    def snapshot(self, max_points=None) -> dict:
        """{run, version, streams: [stream record]} (JSON-able lists; max_points thins every curve further). A stream
        record: IterationStream.metadata() + version, solves, current / previous {solve, x, y} (previous None for
        one solve), per_solve {solve, last_x, final} (one row per solve, the newest included)."""
        with self._lock:
            return {'run': self.run, 'version': self.version,
                    'streams': [record.snapshot(max_points) for record in self._streams.values()]}

    def saved(self) -> list:
        """summary.json 'iteration_history': the stream records of snapshot thinned to SAVED_POINTS points per curve
        (non-finite values stay floats: io.results_io writes them as strings and loads them back)."""
        return self.snapshot(SAVED_POINTS)['streams']


class _Active(threading.local):
    log = None


_ACTIVE = _Active()


def active_log():
    """The IterationLog recording on this thread, None when none is: fetch it once per solve and test `is not None`
    before each add (the cost of a run without a log)."""
    return _ACTIVE.log


def record(stream, x, value):
    """Add value at x to the active log of this thread, if any (one-off records; loops fetch active_log() once)."""
    log = _ACTIVE.log
    if log is not None:
        log.add(stream, x, value)


@contextlib.contextmanager
def activated(log):
    """Record into `log` on this thread for the block (the previous active log back afterwards)."""
    if not isinstance(log, IterationLog):
        raise TypeError(f'activated needs an IterationLog, got {type(log).__name__}')
    previous = _ACTIVE.log
    _ACTIVE.log = log
    try:
        yield log
    finally:
        _ACTIVE.log = previous


@contextlib.contextmanager
def recording():
    """The active log of this thread for the block, else a fresh one activated for it (api runs, self-tests); yields
    the log."""
    log = _ACTIVE.log
    if log is not None:
        yield log
        return
    with activated(IterationLog()) as log:
        yield log
