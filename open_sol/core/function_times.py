"""Function tables of a run (level 'functions' of core.run_times): the time of every function per step of the solve
flow, and by caller.

FunctionTimes keeps its own call stack through sys.setprofile, which sees the calling thread alone. cProfile does not
serve here: from Python 3.12 on its one stack takes the calls of every thread (a return in another thread closes the
innermost open function of this one, whose time is then its caller's), and at a change of the step it forgets the
functions that are open.

    tables = FunctionTimes(clock)
    tables.start(now, step)      # the functions already open are taken from the frames
    tables.switch(now, step)     # from `now` on the time belongs to `step`; open functions go on there with 0 calls
    tables.stop(now)

Every second between start and stop is the own time of exactly one function or the cost of the table itself: the sum is
the clock's by construction (`tables()['...']['seconds'] + ['cost_seconds']`)."""
import os
import re
import sys
from types import CodeType, ModuleType

MAX_FUNCTIONS = 40        # rows per table
MAX_CALLED_ROWS = 15      # library functions whose callers are listed
MAX_CALLERS = 3
_CLOCK_FILES = ('core/run_times.py', 'core/function_times.py')   # their functions are cost, not rows
# functions that wait for the device or copy to / from it
_SYNC_PATTERN = re.compile(r"'get' of 'cupy|asnumpy|'item' of 'cupy|'tolist' of 'cupy|(?<!multiprocessing/)synchronize|"
                           r'from_data\.py|sparse/_\w+\.py:\d+ get$')
# entry of a function under one caller in one step: [calls, own s, cumulative s, {called function: entry} of the
# function in this step (one dict for all its callers), state]; state of a function: [open activations, its key]
_CALLS, _OWN, _CUMULATIVE, _CALLED, _STATE = range(5)


class FunctionTimes:
    def __init__(self, clock):
        self._clock = clock
        self._steps = {}          # step -> {function key: {called function key: entry}}
        self._costs = {}          # step -> [seconds of the table itself]
        self._states = {}         # function key -> state
        self.start = self.switch = self.stop = None
        self._install()

    def _install(self):
        clock, steps, costs, states = self._clock, self._steps, self._costs, self._states
        stack = []                # (entry, start) of the open functions but the innermost
        called = {}               # {function key: called} of the current step
        cost = [0.0]
        top, start, last = None, 0.0, 0.0   # the innermost: its entry and the start of its cumulative time

        def new_entry(caller, key):
            state = states.get(key)
            if state is None:
                state = states[key] = [0, key]
            entry = caller[key] = [0, 0.0, 0.0, called.setdefault(key, {}), state]
            return entry

        def leave(now):
            nonlocal top, start
            state = top[4]
            state[0] -= 1
            if not state[0]:      # a recursive call is inside the outermost one
                top[2] += now - start
            top, start = stack.pop()

        def hook(frame, event, arg):
            nonlocal top, start, last
            now = clock()
            top[1] += now - last
            if event == 'call' or event == 'c_call':
                if event == 'call':
                    key = frame.f_code
                else:
                    owner = arg.__self__
                    key = arg if owner is None or type(owner) is ModuleType else (type(owner), arg.__name__)
                entry = top[3].get(key)
                if entry is None:
                    entry = new_entry(top[3], key)
                entry[0] += 1
                entry[4][0] += 1
                stack.append((top, start))
                top, start = entry, now
            else:
                key = top[4][1]
                if event == 'return':
                    code = frame.f_code
                    if key is not code and any(entry[4][1] is code for entry, _ in stack):
                        while top[4][1] is not code:   # a call whose end was not told
                            leave(now)
                        key = code
                    if key is code and stack:
                        leave(now)
                elif type(key) is not CodeType and stack:   # c_return, c_exception
                    leave(now)
            last = clock()
            cost[0] += last - now

        def settle(now):
            """Book the own time of the innermost function and the cumulative time of all open ones up to `now`."""
            nonlocal start, last
            top[1] += now - last
            seen = set()
            for entry, begun in (*stack, (top, start)):
                if id(entry[4]) not in seen:
                    seen.add(id(entry[4]))
                    entry[2] += now - begun
            stack[:] = [(entry, now) for entry, _ in stack]
            start = last = now

        def enter_step(step, keys, now):
            nonlocal called, cost, top, start, last
            called, cost = steps.setdefault(step, {}), costs.setdefault(step, [0.0])
            entries, caller = [], called.setdefault(None, {})
            for key in keys:
                entry = caller.get(key)
                entries.append(new_entry(caller, key) if entry is None else entry)
                caller = entries[-1][3]
            stack[:] = [(entry, now) for entry in entries[:-1]]
            top, start = entries[-1], now
            last = clock()
            cost[0] += last - now

        def begin(now, step):
            if sys.getprofile() is not None:
                raise ValueError("timing 'functions': another profiler runs in this thread")
            keys, frame = [], sys._getframe()
            while frame is not None:
                keys.append(frame.f_code)
                frame = frame.f_back
            enter_step(step, keys[::-1], now)
            for key in keys:
                states[key][0] += 1
            sys.setprofile(hook)

        def suspend(now):
            """Take the hook out (the calls that follow would change the stack they work on) -> whether it may go in again.
            Time since another program took it out belongs to no function: the sum misses it (mismatch_seconds)."""
            nonlocal last
            if sys.getprofile() is not hook:
                last = now
                return sys.getprofile() is None
            sys.setprofile(None)
            leave(now)                # setprofile and this function: their ends are not told
            leave(now)
            return True

        def switch(now, step):
            free = suspend(now)
            settle(now)
            enter_step(step, [entry[4][1] for entry, _ in stack] + [top[4][1]], now)
            if free:
                sys.setprofile(hook)

        def end(now):
            suspend(now)
            settle(now)

        self.start, self.switch, self.stop = begin, switch, end

    def tables(self, whole_run, names) -> dict:
        """{name of the step (names(step)): table} and that of all steps together under the name `whole_run`. A table:
        seconds (own time of all its functions), cost_seconds, rows and syncs (rows of waits and transfers) by own
        time: [where, name, calls, own s, cumulative s, callers], callers of library functions and syncs [[where,
        name, calls, cumulative s of the function under it]]. calls 0: it was already running when the step began."""
        hook = sys.getprofile()
        sys.setprofile(None)          # of a run that goes on: its tables must not change while they are read
        try:
            return self._read(whole_run, names)
        finally:
            sys.setprofile(hook)

    def _read(self, whole_run, names) -> dict:
        total, result = {}, {}
        for step, functions in self._steps.items():
            rows = {}
            for caller, called in functions.items():
                for key, entry in called.items():
                    for target in (rows, total):
                        row = target.setdefault(key, [0, 0.0, 0.0, {}])
                        by_caller = row[3].setdefault(caller, [0, 0.0])
                        for index in range(3):
                            row[index] += entry[index]
                        by_caller[0] += entry[_CALLS]
                        by_caller[1] += entry[_CUMULATIVE]
            result[names(step)] = _table(rows, self._costs[step][0])
        result[whole_run] = _table(total, sum(cost[0] for cost in self._costs.values()))
        return result


def _table(functions, cost) -> dict:
    rows, seconds = [], 0.0
    for key, (calls, own, cumulative, _by_caller) in functions.items():
        where, name = function_name(key)
        if _is_clock(key):
            cost += own
        else:
            seconds += own
            rows.append(([where, name, calls, own, cumulative], key))
    rows.sort(key=lambda row: (-row[0][3], row[0][0], row[0][1]))
    syncs = [row for row in rows if _SYNC_PATTERN.search(f'{row[0][0]} {row[0][1]}')][:MAX_FUNCTIONS]
    library = [row for row in rows[:MAX_FUNCTIONS] if not _in_package(row[1])][:MAX_CALLED_ROWS]
    shown = {id(row) for row in library + syncs}

    def record(row):
        where, name, calls, own, cumulative = row[0]
        callers = _largest_callers(functions, row[1]) if id(row) in shown else []
        return [where, name, calls, round(own, 6), round(cumulative, 6), callers]
    return {'seconds': round(seconds, 6), 'cost_seconds': round(cost, 6),
            'rows': [record(row) for row in rows[:MAX_FUNCTIONS]], 'syncs': [record(row) for row in syncs]}


def _largest_callers(functions, key) -> list:
    """[[where, name, calls, cumulative s]] of the functions that called `key`. A call by the clock (the wait at the end
    of a span) counts for who called the clock, split by the time in it where they are several."""
    found, clocks = {}, [(key, 1.0, 1.0)]
    for called, calls_scale, seconds_scale in clocks:   # grows while it runs
        for caller, (calls, seconds) in functions[called][3].items():
            calls, seconds = calls * calls_scale, seconds * seconds_scale
            if caller is None:
                continue
            if _is_clock(caller) and len(clocks) < 100:
                above = functions[caller][3].values()
                clocks.append((caller, calls / (sum(entry[0] for entry in above) or 1),
                               seconds / (sum(entry[1] for entry in above) or 1.0)))
            else:
                item = found.setdefault(caller, [0.0, 0.0])
                item[0] += calls
                item[1] += seconds
    largest = sorted(found.items(), key=lambda item: -item[1][1])[:MAX_CALLERS]
    return [[*function_name(caller), max(round(calls), 1), round(seconds, 6)] for caller, (calls, seconds) in largest]


def _is_clock(key) -> bool:
    return key is sys.setprofile or (isinstance(key, CodeType) and function_name(key)[0].startswith(_CLOCK_FILES))


def _in_package(key) -> bool:
    return isinstance(key, CodeType) and 'open_sol' in os.path.normpath(key.co_filename).split(os.sep)[:-1]


def function_name(key) -> tuple:
    """(where, name) of a function key: 'core/grid.py:120' inside open_sol, else the last two parts of the path (no
    folder of the user), '' for a built-in, named as cProfile does."""
    if isinstance(key, CodeType):
        parts = os.path.normpath(key.co_filename).split(os.sep)
        inside = len(parts) - parts[::-1].index('open_sol') if 'open_sol' in parts[:-1] else len(parts) - 2
        return f"{'/'.join(parts[max(inside, 0):])}:{key.co_firstlineno}", key.co_name
    if isinstance(key, tuple):
        owner, name = key
        text = repr(getattr(owner, name, None))
        return '', text if text.startswith('<') and ' at 0x' not in text else f'<built-in method {name}>'
    module = getattr(key, '__module__', None)
    return '', f"<built-in method {f'{module}.' if module else ''}{key.__name__}>"
