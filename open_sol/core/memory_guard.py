"""The memory guards of the direct factors during a run and their override: with solver_defaults.memory_check 'warning'
(guards_overridden, entered by run_study) a factor whose library expects it to be too large starts with a warning.

A guard stays absolute where going on could only fail. Scripts without a study keep every guard."""
import contextlib

_override = None   # _Override while guards_overridden is on, else None


class _Override:
    def __init__(self, report):
        self.report, self.reported = report, set()


@contextlib.contextmanager
def guards_overridden(overridden, report):
    """Context manager: inside, with overridden, the guards call report(text) once per key instead of refusing."""
    global _override
    earlier, _override = _override, _Override(report) if overridden else None
    try:
        yield
    finally:
        _override = earlier


def proceeds_over(text, consequence, key) -> bool:
    """Whether to go on although `text` (the need and the free memory) says no: reported once per key, with what may
    happen; False without an override (the caller refuses)."""
    if _override is None:
        return False
    if key not in _override.reported:
        _override.reported.add(key)
        _override.report(f"{text}. Running anyway (memory_check 'warning'): {consequence}")
    return True
