"""Run times: where the wall time of one run went, by box of the solve flow (summary.json 'run_times').

A clock is active per thread (`recording()`, opened by study.run_study); the module functions `span`, `book`, `part`,
`pass_` and `count` talk to it and do nothing without one. It keeps SELF time: a span opened inside another one stops
the clock of the outer one, so the seconds of all phases add up to the wall time, and what no span holds is the
remainder 'not covered'. A phase is (step key, phase name); step keys are those of the solve flow (`model.solve_flow`),
made only by the functions below.

    with run_times.span(run_times.solver_step('heat', 'linear'), 'solve'):
        ...

GPU: work still queued when a span ends needs a wait to be timed. sync=True (a slow step) waits at both edges, at every
level (off: SYNC_SLOW_STEPS); queued=True (a step of a fast loop) waits only at level 'split' and else counts the time
to start the work, clock 'queued'. Neither: host work, or work that ends in a read of the host, clock 'exact'. No span
inside a captured step graph.

Levels: 'basic' (always on); 'split' waits at every device span, also those the solvers open only at this level
(`level()`); 'functions' is 'basic' with a function table per step and one of the whole run (core.function_times). Both
also take the processor time of every phase and the time in its waits, which would cost 'basic' too much.

The record (`RunTimes.record`, plain JSON data; `check` raises where one breaks a rule):
    version, level, backend ('cpu' | 'gpu' | None)
    wall_seconds               = the seconds of all steps + not_covered_seconds
    not_covered_seconds
    parts                      {'build' | 'study' | 'output': {seconds, not_covered_seconds}}: they add up to the wall
                               time
    steps                      {step key: {seconds, phases {name: {calls, seconds, build_seconds (the share during a
                               build), clock (CLOCKS), cpu_seconds (processor time of the whole program, all
                               threads: far below the seconds it waited, above them several threads worked; None at
                               'basic'), wait_seconds (the part of the seconds spent waiting for the GPU at the ends of
                               spans; None at 'basic' and on the cpu)}}}}, seconds = the sum of its phases
    passes                     [{label, runs, seconds, reused_build, steps {step key: seconds}}] of a repeated study
                               (sweep values, levels, sectors, ...); from pass MAX_PASSES on one entry holds the rest
                               (runs = how many)
    memory                     None (not measured) or {host {baseline_bytes, peak_bytes, method (host_memory
                               .PEAK_METHODS)} of the whole program or None, steps {step key: {device_peak_bytes: the
                               largest size of the whole GPU memory pool at the end of one of its build stages or
                               synced spans}}, {} on the cpu}
    machine                    None (not asked) or {cpu, gpu (None: not used), threads, versions {name: version}}
    first_call                 {imports_seconds, graph_captures (step graphs recorded; None: cpu, none exist)}
    functions                  level 'functions': {step key, 'not covered' or 'whole run': {seconds (own time of all its
                               functions), cost_seconds (of keeping the table), mismatch_seconds (None: both add up to
                               the clock of the step; else by how much they do not: the table is wrong), rows, syncs}},
                               rows and syncs as core.function_times.FunctionTimes.tables
    parallel                   None, or of a study with cases in other processes (model.parallel_cases): {processes (at
                               once, this one too), threads (of each), cases, seconds (of these cases: their passes are
                               in `passes`, not in the steps, which are this process's own), peak_bytes (of all
                               processes together)}
    repeats                    [{cold, wall_seconds, steps {step key: seconds}}] of a run timed several times in one
                               process, in time order: the first is the cold one (imports, kernels, step graphs), the
                               last is the run of this record; else []
Phase names of a build are the owners of its memory ledger (`model.builder`), of a coupling in the study its name."""
import contextlib
import functools
import math
import threading
import time

VERSION = 2
READABLE_VERSIONS = (1, 2)   # 1: no cpu_seconds / wait_seconds, no callers and no cost in the function tables
LEVELS = ('basic', 'split', 'functions')
PARTS = ('build', 'study', 'output')
CLOCKS = ('exact', 'synced', 'queued')   # from good to bad: a phase keeps the worst of its spans
SYNC_SLOW_STEPS = True   # False: a span(sync=True) waits for the GPU only at level 'split' (its clock is then 'queued')
MAX_PHASES = 32          # per step in the record; the smallest beyond it are summed as OTHER_PHASE
MAX_PASSES = 200         # in the record; the last entry sums all later ones
# phase names several solvers and physics share
SET_UP, FACTORISE, SOLVE, SEARCH, STEP = 'set-up', 'factorise', 'solve', 'search', 'step'   # search: of eigenvalues
PRECONDITIONER = 'preconditioner'   # level 'split': its part of an iterative solve
OTHER_PHASE = 'other'
LATER_PASSES = 'all later runs'
NOT_COVERED = 'not covered'      # key of the functions table of time in no span
WHOLE_RUN = 'whole run'          # .. and of that of all steps together
LOADING_PHASE = 'loading program parts'   # first imports of a process, at MODEL_STEP: first_call.imports_seconds
SUM_TOLERANCE = 1e-3     # s: sums of a record agree within it (rounding), book() may exceed its span by it

MODEL_STEP, COUPLINGS_STEP, OUTPUT_STEP = 'model', 'couplings', 'output'
UNPLACED_STEP = 'unplaced'   # work that belongs to no box: a definition gap
_NAMED_STEPS = ('mesh', 'materials', 'physics', 'work', 'solver', 'loop')


# ---- step keys ----
def mesh_step(mesh) -> str:
    return f'mesh:{mesh}'


def materials_step(mesh) -> str:
    return f'materials:{mesh}'


def set_up_step(physics) -> str:
    """The set-up box of a physics (build)."""
    return f'physics:{physics}'


def work_step(physics) -> str:
    """The box of a physics' own work in the study."""
    return f'work:{physics}'


def solver_step(physics, role) -> str:
    return f'solver:{physics}:{role}'


def loop_step(physics_names) -> str:
    """Physics stepped together in one time loop whose steps are too short to be told apart; no box of its own: each of
    theirs shows it."""
    return 'loop:' + '+'.join(physics_names)


def is_step_key(key) -> bool:
    if key in (MODEL_STEP, COUPLINGS_STEP, OUTPUT_STEP, UNPLACED_STEP):
        return True
    kind, separator, name = str(key).partition(':')
    return kind in _NAMED_STEPS and bool(separator and name) and (kind != 'solver' or ':' in name)


# ---- the clock ----
class _Span:
    """One span as a context manager (a class: a tenth of a microsecond counts in a loop over ticks)."""
    __slots__ = ('_times', '_key', '_phase', '_clock_index', '_wait')

    def __init__(self, times, key, phase, clock_index, wait):
        self._times, self._key, self._phase, self._clock_index, self._wait = times, key, phase, clock_index, wait

    def __enter__(self):
        times = self._times
        if self._wait is not None:
            self._wait()   # what was queued before belongs to the enclosing span
        times._push(times._stack[-1][0][0], self._key, self._phase, self._clock_index)

    def __exit__(self, exc_type, _exc, _traceback):
        try:
            if self._wait is not None and exc_type is None:   # after an exception the device may be what failed
                self._wait()
        finally:
            times = self._times
            if times._device_bytes is not None and (self._wait is not None or times._stack[-1][0][0] == 'build'):
                times.device_peaks[self._key] = max(times.device_peaks.get(self._key, 0), times._device_bytes())
            times._pop()


class _Pass:
    __slots__ = ('label', 'runs', 'seconds', 'reused_build', 'steps', 'split')

    def __init__(self, label, reused_build):
        self.label, self.reused_build = label, reused_build
        self.runs, self.seconds, self.steps = 1, 0.0, {}
        self.split = False   # it holds passes of its own, which are listed instead


class RunTimes:
    """The clock of one run. synchronize: waits for the device (None: cpu, nothing is ever queued); clock:
    seconds, for tests; device_bytes: size of the device's memory pool (None: not measured). describe: None or a
    function without arguments that sets `memory` and `machine`, called for every record. Not thread safe: spans come
    from the thread that computes."""

    def __init__(self, level='basic', synchronize=None, clock=time.perf_counter, device_bytes=None):
        self.level = checked_level(level)
        self.backend = None
        self.machine = None
        self.memory = None
        self.describe = None
        self.repeats = []           # the earlier runs of the same model (`repeat_record` of their records)
        self.parallel = None        # the record's 'parallel'
        self.device_peaks = {}      # step key -> bytes
        self.graph_captures = None if synchronize is None else 0
        self._synchronize, self._device_bytes, self._clock = synchronize, device_bytes, clock
        # (part, step key, phase) -> [calls, self seconds, index into CLOCKS, processor seconds, seconds in waits]; key
        # None: no span; the last two only above 'basic'
        self._entries = {}
        self._stack = []      # [((part, key, phase), entry)]
        self._passes, self._open_passes = [], []
        self._tables = None         # FunctionTimes at level 'functions'
        self._booked = {}           # step key -> seconds `book` moved to it: its functions ran under another key
        self._ended = None
        if level == 'functions':
            from .function_times import FunctionTimes   # this level only
            self._tables = FunctionTimes(clock)
        self._charged = self._started = clock()
        if level != 'basic':        # methods of this clock only: 'basic' pays nothing for them
            self._charge = self._charge_with_processor
            self._processor = time.process_time()
        self._push('output', None, None, 0)
        if self._tables is not None:
            self._tables.start(self._charged, None)

    # -- spans
    def _charge(self):
        """Book the time since the last call on the innermost span (and pass); the clock."""
        now = self._clock()
        seconds, self._charged = now - self._charged, now
        (_part, key, _phase), entry = self._stack[-1]
        entry[1] += seconds
        self._add_to_pass(key, seconds)
        return now

    def _charge_with_processor(self):
        processor = time.process_time()
        self._stack[-1][1][3] += processor - self._processor
        self._processor = processor
        return RunTimes._charge(self)

    def _timed_wait(self):
        start = self._clock()
        self._synchronize()
        self._stack[-1][1][4] += self._clock() - start

    def _add_to_pass(self, key, seconds):
        if self._open_passes:
            current = self._open_passes[-1]
            current.seconds += seconds
            if key is not None:
                current.steps[key] = current.steps.get(key, 0.0) + seconds

    def _entry(self, part, key, phase, clock_index):
        entry = self._entries.get((part, key, phase))
        if entry is None:
            if key is not None and not is_step_key(key):
                raise ValueError(f'run times: {key!r} is no step key of the solve flow')
            entry = self._entries[(part, key, phase)] = [0, 0.0, clock_index, 0.0, 0.0]
        elif clock_index > entry[2]:
            entry[2] = clock_index
        return entry

    def _push(self, part, key, phase, clock_index):
        entry = self._entry(part, key, phase, clock_index)
        now = self._charge() if self._stack else None
        entry[0] += 1
        self._stack.append(((part, key, phase), entry))
        if self._tables is not None and now is not None and key != self._stack[-2][0][1]:
            self._tables.switch(now, key)

    def _pop(self):
        now = self._charge()
        (_part, key, _phase), _entry = self._stack.pop()
        if self._tables is not None and key != self._stack[-1][0][1]:
            self._tables.switch(now, self._stack[-1][0][1])

    @property
    def tells_steps_apart(self) -> bool:
        """Whether every short step of a loop can have a span of its own: always on the cpu, on the gpu only at level
        'split' (a wait per step), else the loop is timed as a whole."""
        return self._synchronize is None or self.level == 'split'

    def synchronizes(self, sync, queued) -> bool:
        """Whether a span of these flags waits for the device at its edges."""
        if self._synchronize is None:
            return False
        return (sync or queued) and (self.level == 'split' or (sync and SYNC_SLOW_STEPS))

    def span(self, key, phase, sync=False, queued=False):
        waits = self.synchronizes(sync, queued)
        clock_index = 0 if self._synchronize is None or not (sync or queued) else 1 if waits else 2
        wait = None if not waits else self._synchronize if self.level == 'basic' else self._timed_wait
        return _Span(self, key, phase, clock_index, wait)

    def innermost(self) -> tuple:
        """(step key, phase) of the open span, (None, None) outside every span."""
        return self._stack[-1][0][1:]

    def book(self, key, phase, seconds):
        self._charge()
        (part, open_key, open_phase), source = self._stack[-1]
        seconds = float(seconds)
        if not seconds >= 0.0 or seconds > source[1] + SUM_TOLERANCE:
            raise ValueError(f'run times: {seconds!r} s for {key!r} / {phase!r} are not part of the open span '
                             f'{open_key!r} / {open_phase!r} ({source[1]:.6g} s so far)')
        entry = self._entry(part, key, phase, 0)
        entry[0] += 1
        entry[1] += seconds
        source[1] -= seconds
        if self._tables is not None:
            self._booked[key] = self._booked.get(key, 0.0) + seconds
            self._booked[open_key] = self._booked.get(open_key, 0.0) - seconds
        self._add_to_pass(key, seconds)
        self._add_to_pass(open_key, -seconds)

    def count(self, key, phase, n):
        self._entry(self._stack[-1][0][0], key, phase, 0)[0] += int(n)

    @contextlib.contextmanager
    def part(self, name):
        if name not in PARTS:
            raise ValueError(f"run times: part must be one of {', '.join(PARTS)}, got {name!r}")
        self._push(name, None, None, 0)
        try:
            yield
        finally:
            self._pop()

    @contextlib.contextmanager
    def pass_(self, label, reused_build=False):
        self._charge()
        outer = self._open_passes[-1] if self._open_passes else None
        if outer is not None:
            outer.split, label = True, f'{outer.label}: {label}'
        current = _Pass(str(label), bool(reused_build))
        self._open_passes.append(current)
        try:
            yield
        finally:
            self._charge()
            self._open_passes.pop()
            self._keep_pass(current)

    def _keep_pass(self, current):
        if current.split:   # its passes are listed; the little time between them is in the steps only
            return
        if len(self._passes) < MAX_PASSES:
            self._passes.append(current)
            return
        last = self._passes[-1]
        last.label = LATER_PASSES
        last.runs += 1
        last.seconds += current.seconds
        last.reused_build = last.reused_build and current.reused_build
        for key, seconds in current.steps.items():
            last.steps[key] = last.steps.get(key, 0.0) + seconds

    def take_passes(self, start) -> list:
        """The passes from number `start` on, taken out: `add_passes` puts them back after those of other processes."""
        taken = self._passes[start:]
        del self._passes[start:]
        return taken

    def add_passes(self, passes) -> None:
        for item in passes:
            self._keep_pass(item)

    def passes(self) -> list:
        return list(self._passes)

    # -- function tables
    def _functions(self, steps) -> dict:
        """The function tables, each held against the clock of its step (`steps` of the record, None: not covered)."""
        if self._tables is None:
            return {}
        tables = self._tables.tables(WHOLE_RUN, lambda step: NOT_COVERED if step is None else step)
        for name, table in tables.items():
            clock = (self._charged - self._started if name == WHOLE_RUN else
                     steps[name] - self._booked.get(None if name == NOT_COVERED else name, 0.0))
            difference = table['seconds'] + table['cost_seconds'] - clock
            table['mismatch_seconds'] = (round(difference, 6) if abs(difference) > SUM_TOLERANCE + 0.01 * abs(clock)
                                         else None)
        return tables

    # -- the record
    def close(self):
        """End the clock: later records keep its times."""
        if self._ended is None:
            self._ended = self._charge()
            if self._tables is not None:
                self._tables.stop(self._ended)

    def record(self) -> dict:
        """The record so far (module docstring), of a run that goes on too."""
        if self.describe is not None:
            self.describe()
        if self._ended is None:
            now = self._charge()
            if self._tables is not None:   # book the open functions up to now
                self._tables.switch(now, self._stack[-1][0][1])
        steps, parts = {}, {}
        for (part, key, phase), (calls, seconds, clock_index, processor, waits) in self._entries.items():
            totals = parts.setdefault(part, {'seconds': 0.0, 'not_covered_seconds': 0.0})
            totals['seconds'] += seconds
            if key is None:
                totals['not_covered_seconds'] += seconds
                continue
            entry = steps.setdefault(key, {}).setdefault(phase, [0, 0.0, 0.0, 0.0, 0.0, 0])
            _merge_phase(entry, (calls, seconds, seconds if part == 'build' else 0.0, processor, waits, clock_index))
        loading = steps.get(MODEL_STEP, {}).get(LOADING_PHASE)
        clocks = {key: sum(entry[1] for entry in phases.values()) for key, phases in steps.items()}
        clocks[NOT_COVERED] = sum(totals['not_covered_seconds'] for totals in parts.values())
        record = {'version': VERSION, 'level': self.level, 'backend': self.backend,
                'wall_seconds': round(self._charged - self._started, 6),
                'not_covered_seconds': round(sum(totals['not_covered_seconds'] for totals in parts.values()), 6),
                'parts': {name: {key: round(value, 6) for key, value in parts[name].items()}
                          for name in PARTS if name in parts},
                'steps': {key: _step_record(phases, self.level != 'basic', self._synchronize is not None)
                          for key, phases in steps.items()},
                'passes': [{'label': item.label, 'runs': item.runs, 'seconds': round(item.seconds, 6),
                            'reused_build': item.reused_build,
                            'steps': {key: round(seconds, 6) for key, seconds in item.steps.items()}}
                           for item in self._passes],
                'memory': self.memory, 'machine': self.machine,
                'first_call': {'imports_seconds': 0.0 if loading is None else round(loading[1], 6),
                               'graph_captures': self.graph_captures},
                'functions': self._functions(clocks), 'parallel': self.parallel, 'repeats': []}
        if self.repeats:
            record['repeats'] = [*self.repeats, repeat_record(record, cold=False)]
        return record


def repeat_record(record, cold) -> dict:
    """The entry of a record in the `repeats` of a later run."""
    return {'cold': bool(cold), 'wall_seconds': record['wall_seconds'],
            'steps': {key: step['seconds'] for key, step in record['steps'].items()}}


def _merge_phase(entry, other):
    """entry [calls, seconds, build seconds, processor seconds, seconds in waits, clock index] += other."""
    for index in range(5):
        entry[index] += other[index]
    entry[5] = max(entry[5], other[5])


def _step_record(phases, with_processor, with_waits) -> dict:
    if len(phases) > MAX_PHASES:
        kept = sorted(phases, key=lambda name: -phases[name][1])[:MAX_PHASES - 1]
        rest = [0, 0.0, 0.0, 0.0, 0.0, 0]
        for name, entry in phases.items():
            if name not in kept or name == OTHER_PHASE:
                _merge_phase(rest, entry)
        phases = {name: entry for name, entry in phases.items() if name in kept and name != OTHER_PHASE}
        phases[OTHER_PHASE] = rest
    return {'seconds': round(sum(entry[1] for entry in phases.values()), 6),
            'phases': {name: {'calls': calls, 'seconds': round(seconds, 6), 'build_seconds': round(build, 6),
                              'clock': CLOCKS[clock_index],
                              'cpu_seconds': round(processor, 6) if with_processor else None,
                              'wait_seconds': round(waits, 6) if with_processor and with_waits else None}
                       for name, (calls, seconds, build, processor, waits, clock_index) in phases.items()}}


# ---- the active clock of this thread ----
class _Active(threading.local):
    times = None


_ACTIVE = _Active()
_n_split = 0   # open clocks of level 'split' in any thread: step_part, called often per fast step, asks it first
_NOTHING = contextlib.nullcontext()


def checked_level(level) -> str:
    if level not in LEVELS:
        raise ValueError(f"timing must be one of {', '.join(LEVELS)}, got {level!r}")
    return level


def active():
    """The RunTimes of this thread, None when nothing is timed."""
    return _ACTIVE.times


def level():
    """Level of the active clock, None without one: 'split' lets a solver open the spans that change how it steps."""
    return None if _ACTIVE.times is None else _ACTIVE.times.level


@contextlib.contextmanager
def recording(level='basic', synchronize=None, clock=time.perf_counter, device_bytes=None):
    """Time the block on a new clock -> RunTimes; an outer recording of this thread books the whole block on its open
    span."""
    global _n_split
    times = RunTimes(level, synchronize, clock, device_bytes)
    previous, _ACTIVE.times = _ACTIVE.times, times
    _n_split += level == 'split'
    try:
        yield times
    finally:
        _n_split -= level == 'split'
        _ACTIVE.times = previous
        times.close()


def span(key, phase, sync=False, queued=False):
    """Context manager: the time inside, without that of the spans in it, belongs to `phase` of step `key`. sync /
    queued: device work that may still run at the end (module docstring)."""
    times = _ACTIVE.times
    return _NOTHING if times is None else times.span(key, phase, sync, queued)


def work(physics, phase=STEP):
    """span of one slow step or solve of a physics in the study (one wait at each edge on the gpu)."""
    return span(work_step(physics), phase, sync=True)


def step_part(phase):
    """Context manager at level 'split', else nothing: a part of the open span's step, launched on its own (the step
    graphs are off then: core.step_graphs) and waited for at both edges. The only span allowed inside a step graph's
    block."""
    if not _n_split:
        return _NOTHING
    times = _ACTIVE.times
    if times is None or times.level != 'split':
        return _NOTHING
    key, _ = times.innermost()
    return _NOTHING if key is None else times.span(key, phase, queued=True)


def timed(key, phase):
    """Decorator: every call is a host span of this key and phase."""
    def decorate(function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            with span(key, phase):
                return function(*args, **kwargs)
        return call
    return decorate


def book(key, phase, seconds) -> None:
    """One call of `seconds` that the open span has just spent, moved to (key, phase); ValueError for more than the open
    span has."""
    if _ACTIVE.times is not None:
        _ACTIVE.times.book(key, phase, seconds)


def count(key, phase, n) -> None:
    """n more calls of a phase (a span that holds a batch of k steps: n = k - 1)."""
    if _ACTIVE.times is not None:
        _ACTIVE.times.count(key, phase, n)


def count_graph_capture() -> None:
    """One more CUDA graph was recorded (first_call.graph_captures)."""
    if _ACTIVE.times is not None and _ACTIVE.times.graph_captures is not None:
        _ACTIVE.times.graph_captures += 1


def part(name):
    """Context manager: the block is of the 'build' or the 'study' (outside any: 'output')."""
    return _NOTHING if _ACTIVE.times is None else _ACTIVE.times.part(name)


def pass_(label, reused_build=False):
    """Context manager around one pass of a repeated study. A pass inside a pass is listed as '<outer>: <inner>', the
    outer one then not at all."""
    return _NOTHING if _ACTIVE.times is None else _ACTIVE.times.pass_(label, reused_build)


# ---- checking a record ----
def check(record) -> None:
    """ValueError with every rule of the module docstring that the record breaks."""
    problems = []

    def seconds_of(holder, name, where):
        value = holder.get(name) if isinstance(holder, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                or value < -SUM_TOLERANCE:
            problems.append(f'{where}.{name} is no time: {value!r}')
            return 0.0
        return float(value)

    def same(value, total, where):
        if abs(value - total) > SUM_TOLERANCE:
            problems.append(f'{where}: {value:.6g} s, its parts add up to {total:.6g} s')

    def check_steps(steps, where):
        for key in steps:
            if not is_step_key(key):
                problems.append(f'{where}: {key!r} is no step key')
        return sum(seconds_of(steps, key, where) for key in steps)

    if not isinstance(record, dict) or record.get('version') not in READABLE_VERSIONS:
        raise ValueError(f"run times: no record of version {' or '.join(map(str, READABLE_VERSIONS))}")
    missing = [name for name in ('level', 'backend', 'parts', 'steps', 'passes', 'memory', 'machine', 'first_call',
                                 'functions', 'repeats') if name not in record]
    if missing:
        raise ValueError(f"run times: the record lacks {', '.join(missing)}")
    if record['level'] not in LEVELS:
        problems.append(f"level {record['level']!r}")
    wall = seconds_of(record, 'wall_seconds', 'record')
    not_covered = seconds_of(record, 'not_covered_seconds', 'record')
    total = 0.0
    for key, step in record['steps'].items():
        if not is_step_key(key):
            problems.append(f'steps: {key!r} is no step key')
        seconds, phase_total = seconds_of(step, 'seconds', key), 0.0
        total += seconds
        if not 0 < len(step['phases']) <= MAX_PHASES:
            problems.append(f"{key}: {len(step['phases'])} phases")
        for name, phase in step['phases'].items():
            phase_total += seconds_of(phase, 'seconds', f'{key} / {name}')
            if seconds_of(phase, 'build_seconds', f'{key} / {name}') > phase['seconds'] + SUM_TOLERANCE:
                problems.append(f'{key} / {name}: more seconds at build than in all')
            if phase.get('clock') not in CLOCKS:
                problems.append(f"{key} / {name}: clock {phase.get('clock')!r}")
            if not isinstance(phase.get('calls'), int) or phase['calls'] < 0:
                problems.append(f"{key} / {name}: calls {phase.get('calls')!r}")
        same(seconds, phase_total, key)
    same(wall, total + not_covered, 'wall_seconds')
    for name in record['parts']:
        if name not in PARTS:
            problems.append(f'part {name!r}')
    same(wall, sum(seconds_of(part, 'seconds', name) for name, part in record['parts'].items()), 'parts')
    same(not_covered, sum(seconds_of(part, 'not_covered_seconds', name) for name, part in record['parts'].items()),
         'not_covered_seconds')
    if len(record['passes']) > MAX_PASSES:
        problems.append(f"{len(record['passes'])} passes")
    for item in record['passes']:
        if check_steps(item['steps'], item['label']) > seconds_of(item, 'seconds', item['label']) + SUM_TOLERANCE:
            problems.append(f"pass {item['label']}: its steps take longer than the pass")
    elsewhere = seconds_of(record['parallel'], 'seconds', 'parallel') if record.get('parallel') else 0.0
    if sum(item['seconds'] for item in record['passes']) > wall + elsewhere + SUM_TOLERANCE:
        problems.append('the passes take longer than the run')
    for item in record['repeats']:
        check_steps(item['steps'], 'repeats')
    for key in record['functions']:
        if key not in (NOT_COVERED, WHOLE_RUN) and not is_step_key(key):
            problems.append(f'functions: {key!r} is no step key')
    if problems:
        raise ValueError('run times: ' + '; '.join(problems))
