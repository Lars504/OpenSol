"""CPU self-test: every exception class of the package survives pickle (core.picklable_error), so that a worker process
can hand it to its pool; registered by study.register."""
import builtins
import importlib
import pickle
import re

from ..core.memory_shortage import MemoryShortage
from .schema import Issue, SelfTestCase

_CLASS = re.compile(r'^([ \t]*)class (\w+)\(([^)]*)\)', re.MULTILINE)
_ISSUE = Issue('error', ('physics', 'heat', 'features', 'top'), 'a message')
_MEMORY_ISSUE = Issue('error', ('mesh', 'mesh'), 'a message', memory=MemoryShortage('host', 2, 1, 4))
# arguments of the classes with an __init__ of their own
_ARGUMENTS = {
    'CircuitError': ([_ISSUE],),
    'CircuitMemoryError': ([_MEMORY_ISSUE],),
    'ModePageTooLarge': ({'displacement': 2e6}, 1e6),
    'ModelError': ([_ISSUE, _ISSUE],),
    'ModelMemoryError': ([_MEMORY_ISSUE],),
    'NotEnoughMemoryError': ('a message', _MEMORY_ISSUE.memory),
    'ProfileRefused': ('a message', True),
    'ResultNotApplicable': ('a message', ('stationary',), 'an effect'),
    'RunError': ('a message', 'a traceback', ('a warning',), ('an error',), {'closed': 'Results'}),
    'RunMemoryError': ('a message', 'a traceback', (), (), None, _MEMORY_ISSUE.memory),
    'SnapAhead': (0.5, 1.0, None, None, 'a reason'),
    'UnknownTopicError': ('a message', {'query': 'q'}),
    'WorkerCallError': ('a message', 'a traceback'),
    '_FactorRejected': (ValueError('a message'),),
    '_FirstRunFailed': (('a message', 'a traceback'),),
    '_Stop': ('cancelled', 'a message'),
}


def exception_classes() -> list:
    """[(module name, class name, inside a class or function)] of every exception class in the package's source."""
    from .import_contracts import PACKAGE_DIR, ROOT_PACKAGE
    found = []
    for path in sorted(PACKAGE_DIR.rglob('*.py')):
        text = path.read_text(encoding='utf-8')
        module = '.'.join((ROOT_PACKAGE, *path.relative_to(PACKAGE_DIR).with_suffix('').parts))
        found += [(module, name, bool(indent), {base.split('.')[-1].strip() for base in bases.split(',')})
                  for indent, name, bases in _CLASS.findall(text)]
    known = {name for name, value in vars(builtins).items()
             if isinstance(value, type) and issubclass(value, BaseException)}
    count = 0
    while count != len(known):
        count = len(known)
        known |= {name for _, name, _, bases in found if bases & known}
    return [(module, name, nested) for module, name, nested, bases in found if bases & known]


def _round_trip_error(module, name, nested) -> str:
    """What is wrong with the pickled copy of one class; '' for nothing."""
    if nested:
        return 'defined inside a class or function, where pickle cannot find it: move it to module level'
    error_type = getattr(importlib.import_module(module), name)
    arguments = _ARGUMENTS.get(name)
    if arguments is None:
        if '__init__' in vars(error_type):
            return 'has its own __init__: add its arguments to selftests_picklable_errors._ARGUMENTS'
        arguments = ('a message',)
    error = error_type(*arguments)
    error.set_later = [1.0]
    not_sent = getattr(error, 'not_sent', ())
    try:
        copy = pickle.loads(pickle.dumps(error))
    except Exception as exc:
        return f'pickle raises {type(exc).__name__}: {exc}; take core.picklable_error.PicklableError as its first base'
    expected = {key: None if key in not_sent else value for key, value in vars(error).items()}
    if type(copy) is not error_type or str(copy) != str(error) or repr(vars(copy)) != repr(expected):
        return f'comes back as {copy!r} with {vars(copy)}; take core.picklable_error.PicklableError as its first base'
    return ''


def _check_picklable(_results):
    from .builder import ModelError
    classes = exception_classes()
    problems = {f'{module}.{name}': problem for module, name, nested in classes
                if (problem := _round_trip_error(module, name, nested))}
    names = {name for _, name, _ in classes}
    problems |= {name: 'in _ARGUMENTS, but no such class' for name in _ARGUMENTS if name not in names}
    error = ModelError([_ISSUE])
    error.held = lambda: None   # pickle refuses it
    if pickle.loads(pickle.dumps(error)).held is not None:
        problems['an attribute that pickle refuses'] = 'does not arrive as None'
    return {'measured': len(problems), 'expected': 0, 'error': float(len(problems)), 'tolerance': 0.0,
            'details': {'n_classes': len(classes), 'problems': problems}}


PICKLABLE_ERROR_SELFTEST_CASES = (
    SelfTestCase(
        name='picklable_errors',
        label='Exceptions between processes',
        description='CPU: every exception class of the package, found in its source, comes back from pickle with its '
                    'type, text and attributes (else a process pool whose worker raises it waits for ever). error = '
                    'number of classes that do not, tolerance 0.',
        specs=lambda: {},
        check=_check_picklable,
        max_wall_time=30.0),
)
