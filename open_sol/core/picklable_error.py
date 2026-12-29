"""PicklableError: base of the exceptions whose __init__ does not take their args, so that they can be sent between
processes. Without it pickle calls the class with str(error): that raises in the process that receives it, and a
multiprocessing pool then waits for ever. Standard library only."""
import pickle


class PicklableError:
    """Mixin, first base of such an exception (class ModelError(PicklableError, Exception)): pickle and copy give the
    same type, text and attributes, those set after the construction too. An attribute named in `not_sent` or that
    pickle refuses arrives as None."""

    not_sent = ()

    def __reduce__(self):
        args = tuple(value if _can_pickle(value) else str(value) for value in self.args)
        attributes = {name: value if name not in self.not_sent and _can_pickle(value) else None
                      for name, value in self.__dict__.items()}
        return _restored, (type(self), args, attributes)


def _restored(error_type, args, attributes):
    """The exception as it was sent, without its __init__."""
    error = error_type.__new__(error_type, *args)
    error.args = args
    error.__dict__.update(attributes)
    return error


def _can_pickle(value) -> bool:
    try:
        pickle.dumps(value)
    except Exception:   # any type may raise anything in its own __reduce__
        return False
    return True
