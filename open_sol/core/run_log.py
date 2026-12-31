"""Lines a solver writes into the log of the run while it computes: `tell` sends one to the log that the study made
active on this thread (`told_to`); what a solver finds out at the end goes the way of its warnings instead."""
import contextlib
import threading


class _Active(threading.local):
    log = None


_ACTIVE = _Active()


def tell(level, message) -> None:
    """One line ('info' / 'warning') for the reader of the run's log; nothing when no run listens."""
    if _ACTIVE.log is not None:
        _ACTIVE.log(level, message)


@contextlib.contextmanager
def told_to(log):
    """log(level, message) gets the lines of this thread inside the block."""
    previous, _ACTIVE.log = _ACTIVE.log, log
    try:
        yield
    finally:
        _ACTIVE.log = previous


def modes_text(modes, shown=3) -> str:
    """': f = 5.1e+09 Hz; f = 5.2e+09 Hz; 4 more' of solved modes (their text()), '' without any: the result in the log
    line of an eigen solve, whose summary() ends with it. How the solver did it is its solver_summary(), a line of its
    own (study._log_modes)."""
    listed = [mode.text() for mode in modes[:shown]]
    if len(modes) > shown:
        listed.append(f'{len(modes) - shown} more')
    return ': ' + '; '.join(listed) if listed else ''
