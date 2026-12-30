"""Spans of the run times (core.run_times) around the work of a solver runtime: `timed` on its methods, `span` inside
them. A runtime writes to the solver box of the solve flow named by its attribute `flow_step` (a step key, set by
model.builder; None, e.g. in a script: nothing is timed). A call inside one of the same phase, or a solve inside a
factorisation (its probes), stays in the outer one, so calls count what the caller asked for. solvers.timed_direct does
the same for sparse_direct, whose file is hashed."""
import contextlib
import functools

# phase names (core.run_times has the same ones: core is imported inside functions only here)
SET_UP, FACTORISE, SOLVE, SEARCH = 'set-up', 'factorise', 'solve', 'search'
PRECONDITIONER = 'preconditioner'
_NOTHING = contextlib.nullcontext()
_run_times = None


def active_clock():
    """The RunTimes of this thread, None when nothing is timed."""
    global _run_times
    if _run_times is None:
        from ..core import run_times
        _run_times = run_times
    return _run_times.active()


def span(flow_step, phase, sync=False, queued=False):
    """Context manager: the time inside is `phase` of the box `flow_step` (sync / queued: core.run_times)."""
    times = None if flow_step is None else active_clock()
    if times is None:
        return _NOTHING
    key, open_phase = times.innermost()
    if key == flow_step and (open_phase == phase or (phase == SOLVE and open_phase == FACTORISE)):
        return _NOTHING
    return times.span(flow_step, phase, sync, queued)


def part_span(phase):
    """Context manager: a part of the open span's box under a phase name of its own (a component, e.g. a preconditioner,
    that does not know its box); nothing outside every span."""
    times = active_clock()
    key = None if times is None else times.innermost()[0]
    return _NOTHING if key is None else times.span(key, phase)


def splits() -> bool:
    """Whether the run times are at level 'split': a solver may then time the parts of its steps (split_part), with
    its recorded graphs off."""
    times = active_clock()
    return times is not None and times.level == 'split'


def split_part(phase):
    """Context manager at level 'split', else nothing: a part of the open span, waited for at both edges
    (core.run_times.step_part)."""
    return _NOTHING if active_clock() is None else _run_times.step_part(phase)


def count(flow_step, phase, n) -> None:
    """n more calls of the phase of a box (a block of k right-hand sides in one span: k - 1)."""
    times = None if flow_step is None or n <= 0 else active_clock()
    if times is not None:
        times.count(flow_step, phase, n)


def count_graph_capture() -> None:
    """One more CUDA graph was recorded (core.run_times.count_graph_capture)."""
    if active_clock() is not None:
        _run_times.count_graph_capture()


def timed(phase, sync=False, queued=False):
    """Decorator of a method of an object with `flow_step`: every call is a `phase` of that box."""
    def decorate(method):
        @functools.wraps(method)
        def call(self, *args, **kwargs):
            with span(self.flow_step, phase, sync, queued):
                return method(self, *args, **kwargs)
        return call
    return decorate
