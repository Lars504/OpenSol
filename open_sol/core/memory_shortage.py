"""NotEnoughMemoryError: common base of every refusal or failure for which too little memory (host RAM or GPU) is the
only reason; MemoryShortage: its numbers as run records keep them. No other package module at module level, so the
solver runtimes import it there."""
from dataclasses import asdict, dataclass

from .picklable_error import PicklableError

HOST, GPU = MEMORY_PLACES = ('host', 'gpu')
_MAX_CAUSES = 10


@dataclass(frozen=True)
class MemoryShortage:
    """What did not fit: where ('host' RAM or 'gpu'), needed_bytes (at least), available_bytes at that moment (gpu: the
    budget) and total_bytes of this machine; None where not known. A later try can only help while needed_bytes is
    below total_bytes."""
    where: str
    needed_bytes: int | None = None
    available_bytes: int | None = None
    total_bytes: int | None = None

    def __post_init__(self):
        if self.where not in MEMORY_PLACES:
            raise ValueError(f"where must be one of {', '.join(MEMORY_PLACES)}, got {self.where!r}")

    def record(self) -> dict:
        """{'where', 'needed_bytes', 'available_bytes', 'total_bytes'} for JSON."""
        return asdict(self)


class NotEnoughMemoryError(PicklableError, MemoryError):
    """Too little memory was the only reason: where ('host' | 'gpu'), needed_bytes, available_bytes, total_bytes
    (MemoryShortage; None where not known). First base of a class that is another package error as well (pickle needs
    MemoryError's own __new__)."""

    place = HOST   # where, for an error without numbers

    def __init__(self, message='', shortage=None):
        super().__init__(message)
        self.shortage = shortage

    where = property(lambda self: self.place if self.shortage is None else self.shortage.where)
    needed_bytes = property(lambda self: self._number('needed_bytes'))
    available_bytes = property(lambda self: self._number('available_bytes'))
    total_bytes = property(lambda self: self._number('total_bytes'))

    def _number(self, name):
        return None if self.shortage is None else getattr(self.shortage, name)


class MemoryRefusedError(NotEnoughMemoryError, ValueError):
    """A size check refused before anything was allocated."""


def host_shortage(needed, available) -> MemoryShortage:
    """MemoryShortage of the host RAM."""
    from .host_memory import total_bytes
    return MemoryShortage(HOST, _whole(needed), _whole(available), total_bytes())


def gpu_shortage(needed, available) -> MemoryShortage:
    """MemoryShortage of the graphics card."""
    from . import gpu_memory
    try:
        total = int(gpu_memory.budget_device_info().total_bytes)
    except Exception:   # no card here, or its driver fails after the error that is being described
        total = None
    return MemoryShortage(GPU, _whole(needed), _whole(available), total)


def shortage_of(exc) -> MemoryShortage | None:
    """The MemoryShortage behind an exception: its own, that of a cause (raise ... from), or a failed allocation of
    the host or the GPU; None when it has another reason. An error met while a MemoryError was handled is another
    reason, a GPU allocation failure is found there too (gpu_memory.is_out_of_memory)."""
    from . import gpu_memory, host_memory
    if isinstance(exc, NotEnoughMemoryError):
        return exc.shortage or MemoryShortage(exc.place)
    if gpu_memory.is_out_of_memory(exc):   # before the causes: cupy's error is a MemoryError too
        return gpu_shortage(*gpu_memory.failed_allocation(exc))
    link = exc
    for _ in range(_MAX_CAUSES):
        if link is None:
            break
        if isinstance(link, NotEnoughMemoryError):
            return link.shortage or MemoryShortage(link.place)
        if isinstance(link, MemoryError):   # numpy's knows the size of the array
            return host_shortage(getattr(link, '_total_size', None), host_memory.available_bytes())
        link = link.__cause__
    return None


def worst_shortage(shortages) -> MemoryShortage | None:
    """The one with the largest needed / available when every entry is a MemoryShortage; None when one is None
    (another reason) or without entries."""
    shortages = list(shortages)
    if not shortages or any(shortage is None for shortage in shortages):
        return None
    return max(shortages, key=_excess)


def _excess(shortage):
    if shortage.needed_bytes is None or shortage.available_bytes is None:
        return 0.0
    return shortage.needed_bytes / max(shortage.available_bytes, 1)


def _whole(size):
    return None if size is None else int(size)
