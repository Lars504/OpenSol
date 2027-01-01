"""GPU-synchronised times of chosen functions of open_sol in the run of one model: where the time of one phase of a
step goes on the graphics card. `run --timing functions` sees only how long a function takes to start its GPU work;
here the program waits for the card before and after every call of the chosen functions, so the work counts in the
function that started it. Everything else about times is in the run itself (tools_profilers/README.md).

    python tools_profilers/time_profilers/gpu_function_times.py MODEL.json solvers.block_eigen
    python tools_profilers/time_profilers/gpu_function_times.py MODEL.json fem.diffusion3d:FEMDiffusionSystem3D.assemble \\
        solvers.multigrid --repeat 3 [--against OLD.json] [--checkout FOLDER]

A name is a module below open_sol (every function and method written in it), module:Class (its methods) or
module:function / module:Class.method. Name the functions of a phase, not the kernels of a step: every timed call waits
for the card twice; --no-sync shows what the waits cost. The model of a self-test run is model.json in its run folder.

The first run is the warm-up and is not counted. Columns: calls; own = without the timed functions called inside; all =
with them; wait = the part of it spent at the end waiting for work the function had left queued (near 0: the processor
is the limit). Written to out/gpu_function_times/<model>_<date>.json; --against such a file (another version of the
program: --checkout) lists the largest changes first."""
import argparse
import functools
import importlib
import inspect
import json
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]   # time_profilers -> tools_profilers -> repository
OUT = HERE / 'out' / 'gpu_function_times'
COMPARED_SETTINGS = ('model', 'set', 'functions', 'backend', 'timing', 'synchronised')   # must agree for --against


class FunctionTimers:
    """Calls, own, whole and waiting seconds per wrapped function, of the thread that made this object alone."""

    def __init__(self, synchronize):
        self.records = {}      # label -> [calls, own s, all s, wait s]
        self._synchronize = synchronize
        self._inner = []       # seconds of the timed calls inside each open call
        self._open = {}        # label -> open calls: a recursive function counts its whole time once
        self._thread = threading.get_ident()

    def reset(self):
        for record in self.records.values():
            record[:] = [0, 0.0, 0.0, 0.0]

    def timed(self, label, function):
        record = self.records[label] = [0, 0.0, 0.0, 0.0]

        @functools.wraps(function)
        def call(*args, **kwargs):
            if threading.get_ident() != self._thread:
                return function(*args, **kwargs)
            self._synchronize()   # what was queued before belongs to the caller
            started = time.perf_counter()
            self._inner.append(0.0)
            self._open[label] = self._open.get(label, 0) + 1
            try:
                return function(*args, **kwargs)
            finally:
                returned = time.perf_counter()
                self._synchronize()
                ended = time.perf_counter()
                seconds = ended - started
                self._open[label] -= 1
                record[0] += 1
                record[1] += seconds - self._inner.pop()
                record[2] += 0.0 if self._open[label] else seconds
                record[3] += ended - returned
                if self._inner:
                    self._inner[-1] += seconds
        return call


def plain_function(raw):
    """The function under a class or module attribute; None for anything else (a property, a cache, a generator, whose
    work is done later, in its caller)."""
    function = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
    return function if isinstance(function, FunctionType) and not inspect.isgeneratorfunction(function) else None


def functions_named(name):
    """[(owner, attribute)] of the functions a name on the command line stands for; raises for one that is not there."""
    module_name, _, inside = name.removeprefix('open_sol.').partition(':')
    module = importlib.import_module(f'open_sol.{module_name}')
    owner = module
    for part in inside.split('.') if inside else ():
        parent, owner = owner, inspect.getattr_static(owner, part)
    if inside and not isinstance(owner, type):
        if plain_function(owner) is None:
            raise TypeError(f'{name} is no plain function or class: {type(owner).__name__}')
        holder = (next(base for base in parent.__mro__ if part in vars(base)) if isinstance(parent, type) else
                  sys.modules[owner.__module__])   # an imported or inherited one is timed where it is written
        return [(holder, part)]
    owners = [owner] if inside else [module, *(value for value in vars(module).values() if isinstance(value, type)
                                               and value.__module__ == module.__name__)]
    return [(holder, attribute) for holder in owners for attribute, raw in vars(holder).items()
            if (function := plain_function(raw)) is not None and function.__module__ == module.__name__
            and (not attribute.startswith('__') or attribute in ('__init__', '__call__'))]


def wrap(timers, names):
    """Time every named function. Before the registry of open_sol exists: it keeps the function objects it is given."""
    chosen = dict.fromkeys(place for name in names for place in functions_named(name))
    if not chosen:
        raise ValueError(f"no functions in {', '.join(names)}")
    for owner, attribute in chosen:
        raw = vars(owner)[attribute]
        module = owner.__module__ if isinstance(owner, type) else owner.__name__
        label = f"{module.removeprefix('open_sol.')}:{owner.__name__ + '.' if isinstance(owner, type) else ''}{attribute}"
        replacement = timers.timed(label, plain_function(raw))
        if isinstance(raw, (staticmethod, classmethod)):
            replacement = type(raw)(replacement)
        setattr(owner, attribute, replacement)
        if not isinstance(owner, type):   # the modules that imported it by name
            for other in [module for name, module in sys.modules.items() if name.startswith('open_sol')]:
                for key in [key for key, value in vars(other).items() if value is raw]:
                    setattr(other, key, replacement)


def measure(options) -> dict:
    """The record of the timed runs (module docstring)."""
    from open_sol import api
    from open_sol.core.backend import gpu_available, synchronize
    from open_sol.core.machine import machine_record
    if options.backend == 'gpu' and not gpu_available():
        raise SystemExit('no usable GPU. On the processor use: python -m open_sol run MODEL.json --timing functions')
    waits = options.backend == 'gpu' and options.sync
    timers = FunctionTimers(functools.partial(synchronize, 'gpu') if waits else lambda: None)
    wrap(timers, options.functions)
    walls, tables = [], []
    for index in range(options.repeat + 1):
        timers.reset()
        with tempfile.TemporaryDirectory() as folder:
            started = time.perf_counter()
            results = api.run(str(options.model), folder, parameters=dict(options.set), backend=options.backend,
                              save_arrays=False, timing=options.timing, history=False)
            seconds = time.perf_counter() - started
            status = results.status
            results.close(copy_to_host=False)
        if status != 'completed':
            raise RuntimeError(f'the run ended {status}')
        print(f"{'warm-up' if index == 0 else f'run {index}'}: {seconds:.3f} s", flush=True)
        if index:
            walls.append(seconds)
            tables.append({label: list(record) for label, record in timers.records.items()})
    table = {label: [tables[-1][label][0], *(statistics.median(entry[label][column] for entry in tables)
                                             for column in (1, 2, 3))] for label in timers.records}
    return {'settings': {'model': options.model.name, 'set': dict(options.set), 'backend': options.backend,
                         'timing': options.timing, 'synchronised': waits, 'functions': options.functions},
            'code': str(REPOSITORY if options.checkout is None else options.checkout),
            'machine': machine_record(options.backend), 'wall_seconds': walls,
            'columns': ['calls', 'own_seconds', 'all_seconds', 'wait_seconds'], 'functions': table}


def show(record, earlier, top):
    """Print the functions, most own time first; with an earlier record the largest changes of it first."""
    wall = statistics.median(record['wall_seconds'])
    table = {label: row for label, row in record['functions'].items() if row[0]}
    before = {} if earlier is None else {label: row for label, row in earlier['functions'].items() if row[0]}
    rows = {label: (table.get(label, (0, 0.0, 0.0, 0.0)), before.get(label, (0, 0.0, 0.0, 0.0)))
            for label in dict.fromkeys((*table, *before))}
    if earlier is not None:
        for key in COMPARED_SETTINGS:
            if record['settings'][key] != earlier['settings'][key]:
                print(f"differs from the earlier record: {key} {earlier['settings'][key]} before, "
                      f"{record['settings'][key]} now")
        if earlier['machine'] != record['machine']:
            print('differs from the earlier record: the machine, its threads or its libraries')
    order = sorted(rows, key=lambda label: -abs(rows[label][0][1] - rows[label][1][1]))
    print(f"{'calls':>8} {'own ms':>10} {'all ms':>10} {'wait ms':>10}"
          + (f" {'own before':>11} {'change':>10}" if earlier is not None else '') + '  function')
    for label in order[:top]:
        (calls, own, whole, wait), (_, own_before, _, _) = rows[label]
        print(f'{calls:>8} {1e3 * own:>10.2f} {1e3 * whole:>10.2f} {1e3 * wait:>10.2f}'
              + (f' {1e3 * own_before:>11.2f} {1e3 * (own - own_before):>+10.2f}' if earlier is not None else '')
              + f'  {label}')
    if len(order) > top:
        print(f'({len(order) - top} more in the file)')
    print(f'whole run {1e3 * wall:.1f} ms, of it {1e3 * (wall - sum(row[1] for row in table.values())):.1f} ms in '
          f"no timed function; {len(record['functions']) - len(table)} chosen functions were never called")


def assignment(text):
    name, equals, expression = text.partition('=')
    if not equals:
        raise argparse.ArgumentTypeError(f'NAME=EXPR expected, got {text!r}')
    return name.strip(), expression.strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path, help='model JSON file')
    parser.add_argument('functions', nargs='+', metavar='MODULE[:NAME]', help='what to time, e.g. solvers.block_eigen')
    parser.add_argument('--set', action='append', default=[], type=assignment, metavar='NAME=EXPR',
                        help='override a model parameter (repeatable)')
    parser.add_argument('--backend', choices=('gpu', 'cpu'), default='gpu', help='default gpu')
    parser.add_argument('--repeat', type=int, default=1, help='timed runs after the warm-up; their median (default 1)')
    parser.add_argument('--no-sync', dest='sync', action='store_false', help='do not wait for the GPU at the calls')
    parser.add_argument('--timing', choices=('split', 'basic'), default='split',
                        help='split (default) turns the recorded step graphs off: inside one nothing can be waited for; '
                             'basic leaves them on')
    parser.add_argument('--against', type=Path, metavar='FILE', help='an earlier record to compare with')
    parser.add_argument('--checkout', type=Path, metavar='FOLDER', help='time the open_sol of this other checkout')
    parser.add_argument('--top', type=int, default=40, help='rows printed (default 40)')
    options = parser.parse_args(argv)
    if options.repeat < 1:
        parser.error('--repeat must be at least 1')
    earlier = None if options.against is None else json.loads(options.against.read_text(encoding='utf-8'))
    sys.path.insert(0, str(REPOSITORY))
    import tools_profilers  # noqa: F401 (turns the mesh cache on disk off)
    if options.checkout is not None:
        options.checkout = options.checkout.resolve()
        sys.path.insert(0, str(options.checkout))
    import open_sol
    found = Path(open_sol.__file__).resolve().parents[1]
    if found != (options.checkout or REPOSITORY):
        raise ImportError(f'open_sol was imported from {found}, not from {options.checkout or REPOSITORY}')
    record = measure(options)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{options.model.stem}_{time.strftime('%Y-%m-%d_%H%M%S')}.json"
    path.write_text(json.dumps(record, indent=1), encoding='utf-8')
    show(record, earlier, options.top)
    print(f'written {path}')


if __name__ == '__main__':
    main()
