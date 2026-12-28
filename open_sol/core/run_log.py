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
