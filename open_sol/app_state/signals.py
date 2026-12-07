"""Qt-free synchronous signals for the shared model document: `Signal(*types)` as a class attribute gives every instance
its own signal with connect / disconnect / emit (the QtCore.Signal call shape the Qt GUI uses); no threads, no queue.

Handlers run in connection order on the emitting thread, before emit returns. A handler that raises is reported to
sys.excepthook (the Qt GUI's Messages tab, else stderr) and the remaining handlers still run, as with a Qt direct
connection: an emitter's state stays consistent whatever one view does. Handlers are held by strong reference: an
owner that goes away before the emitter must disconnect (Qt dropped the slots of a deleted QObject; this does not).
"""
import sys

__all__ = ['Signal']


class Signal:
    """Declare as a class attribute (`changed = Signal(str, object)`); `instance.changed` is that instance's own
    signal, made on first access. `types` only fix the argument count emit checks (no conversion)."""

    __slots__ = ('_types', '_name', '_handlers', '_bound')

    def __init__(self, *types):
        self._types = types
        self._name = None
        self._handlers = []
        self._bound = False                  # False: the class attribute (no handlers, no emits)

    def __set_name__(self, owner, name):
        self._name = name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        if self._name is None:
            raise TypeError('a Signal must be a class attribute (assigned in a class body)')
        # non-data descriptor: once stored in the instance dict, attribute lookup finds it there, not here
        bound = Signal(*self._types)
        bound._name = self._name
        bound._bound = True
        instance.__dict__[self._name] = bound
        return bound

    def connect(self, handler):
        """Call handler(*args) on every emit, after the handlers connected before it (a second connect: twice)."""
        self._require_bound()
        if not callable(handler):
            raise TypeError(f'signal {self._name!r}: handler {handler!r} is not callable')
        self._handlers.append(handler)

    def disconnect(self, handler):
        """Remove one connection of handler (equal bound methods match); ValueError when it is not connected."""
        try:
            self._handlers.remove(handler)
        except ValueError:
            raise ValueError(f'signal {self._name!r}: {handler!r} is not connected') from None

    def emit(self, *args):
        """Call every handler connected now with args (a handler connected or disconnected during the emit takes
        effect from the next one); an exception of a handler goes to sys.excepthook, the others still run."""
        self._require_bound()
        if len(args) != len(self._types):
            raise TypeError(f'signal {self._name!r} takes {len(self._types)} argument(s), got {len(args)}')
        for handler in tuple(self._handlers):
            try:
                handler(*args)
            except Exception as exc:   # noqa: BLE001 - reported loudly, the other views must still see the change
                sys.excepthook(type(exc), exc, exc.__traceback__)

    def handler_count(self) -> int:
        return len(self._handlers)

    def _require_bound(self):
        if not self._bound:
            raise TypeError(f'signal {self._name!r} of the class: connect / emit the signal of an instance')
