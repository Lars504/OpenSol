"""The tables of `times` over the runs that records.read found: where the time went, what is slower than its peers, how
the solvers grow, how good the prices of the machine profile are, iterations out of line, changes since an earlier run.

`build` returns the content of times.json. A time is always one that a clock of the run measured; first imports and the
runs too short to tell anything are summed apart, never dropped. Every comparison names what it was compared with."""
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core import run_times
from ..core.time_estimate import PRICE_BAND
from ..model.selftest_cache import QUICK_TRACE
from . import records

FORMAT, VERSION = 'open_sol.times', 1
MIN_RUN_SECONDS = 1.0      # default of min_run: a shorter run is mostly set-up; its time is told as one sum
NOISE_SECONDS = 0.05       # a difference or a phase below it says nothing: one run each, on a computer that does more
PEER_WINDOW = 4.0          # peers of a point: sizes within this factor either way
PEER_COUNT = 4             # .. and at least so many of them, from other tests
PEER_RATIO = 2.5           # slower than the median of its peers by this: listed
FIT_POINTS, FIT_SPREAD = 5, 8.0   # an exponent needs so many sizes, the largest so many times the smallest
CHANGE_BAND = 1.25         # smallest ratio of two runs that counts as a change
TOP_COMMANDS, COMMANDS_PER_METHOD = 10, 2
SOLVER, WORK = 'solver', 'work'
_QUOTED = re.compile(r"'[^']*'")
_ITERATIONS = ('cg_iterations', 'iterations', 'krylov_iterations', 'gmres_iterations')
_TIMER_PHASE = ((re.compile(r'(factor|factorize|shift_factor)_seconds$'), run_times.FACTORISE),
                (re.compile(r'^eigen_seconds$'), run_times.SEARCH), (re.compile(r'(solve|shift)_seconds$'), run_times.SOLVE))
_PRECONDITIONER = 'preconditioner'   # phase of an iterative solve at level 'split'
_FACTORISE_UNITS = ('factorisation', 'plan', 'setup')

UNITS = {'seconds': 's', 'worst_seconds': 's', 'seconds_before': 's', 'measured_seconds': 's', 'estimated_seconds': 's',
         'expected_seconds': 's', 'gain_seconds': 's', 'check_seconds': 's', 'difference': 's', 'wall_seconds': 's',
         'seconds_per_unit': 's', 'seconds_at_largest': 's', 'own_seconds': 's',
         'factorise': 's', 'solve': 's'}


def table(title, note, columns, rows) -> dict:
    """One table of times.json: rows [{column: value or None}]."""
    return {'title': title, 'note': note, 'columns': list(columns),
            'units': {name: UNITS[name] for name in columns if name in UNITS},
            'rows': [{name: short(row.get(name)) for name in columns} for row in rows]}


def short(value):
    return float(f'{value:.4g}') if isinstance(value, (float, np.floating)) else value


# ---- the runs, step by step ----
@dataclass(frozen=True)
class Step:
    """A step of the solve flow in one run. seconds: without the first imports; size: unknowns of the solver's system
    (size_kind 'unknowns'), else cells / elements of its mesh ('cells'), None: not known."""
    run: dict
    key: str
    kind: str            # solver | work | physics | mesh | materials | model | couplings | output | loop | unplaced
    title: str           # '<physics type>: linear solver', the same in every run
    method: str          # of a solver: type, settings that choose the method, precision, backend
    seconds: float
    phases: dict
    counters: dict
    size: float | None
    size_kind: str

    @property
    def record(self):
        return self.run['record']

    @property
    def name(self):
        return run_name(self.run)


def run_name(run) -> str:
    return '/'.join(filter(None, (run['name'], run['variant'], run['run'])))


def steps_of(run) -> list:
    record, found = run['record'], []
    for key, entry in record['steps'].items():
        kind, _, rest = key.partition(':')
        phases = {name: phase for name, phase in entry['phases'].items() if name != run_times.LOADING_PHASE}
        solver = record['solvers'].get(key) or {}
        physics = rest.split(':')[0]
        size, size_kind = _size(record, key, kind, physics)
        found.append(Step(run, key, kind, _title(record, kind, rest), method_name(solver) if kind == SOLVER else '',
                          sum(phase['seconds'] for phase in phases.values()), phases, solver.get('counters') or {},
                          size, size_kind))
    return found


def _title(record, kind, rest) -> str:
    def type_of(name):
        return (record['physics'].get(name) or {}).get('type') or name
    if kind == SOLVER:
        physics, _, role = rest.partition(':')
        return f'{type_of(physics)}: {role} solver'
    if kind == WORK:
        return f'{type_of(rest)}: work in the study'
    if kind == 'physics':
        return f'{type_of(rest)}: set-up'
    if kind == 'loop':
        return f"{' + '.join(type_of(name) for name in rest.split('+'))}: stepped together"
    return {'mesh': 'meshing', 'materials': 'materials', 'model': 'model checks and estimates', 'couplings': 'couplings',
            'output': 'results and output'}.get(kind, kind)


def method_name(solver) -> str:
    """'pcg multigrid, double, cpu': the solver type, the settings in words (the back end that ran, not 'auto'; the
    pivot threshold where host SuperLU ran)."""
    settings, counters = solver['settings'], solver['counters']
    words = [counters.get('back_end') or counters.get('linear_back_end')]
    words += [value for name, value in settings.items() if isinstance(value, str) and 'precision' not in name
              and name not in ('back_end', 'factorization', 'pivoting') and value != 'auto']
    if counters.get('pivot_threshold') is not None:
        words.append(f"pivot {counters['pivot_threshold']:g}")
    return ', '.join((' '.join([solver['type'], *dict.fromkeys(str(word) for word in words if word)]),
                      solver['precision'], solver['backend']))


def _size(record, key, kind, physics) -> tuple:
    if kind == SOLVER:
        sizes = [group['unknowns'] for group in (record['estimate'] or {}).get('groups', ())
                 if group['step'] == key and group['unknowns']]
        own = (record['solvers'].get(run_times.work_step(physics)) or {}).get('counters', {}).get('unknowns')
        if sizes or own:
            return float(max(sizes, default=own)), 'unknowns'
    entry = record['physics'].get(physics) if kind in (SOLVER, WORK, 'physics') else None
    cells = (entry or {}).get('cells') if entry is not None else record['cells']
    return (float(cells), 'cells') if cells else (None, 'cells')


@dataclass(frozen=True)
class Point:
    """count units of one phase of a step on a system of one size, and their seconds."""
    step: Step
    group: tuple         # what it is compared with: method (work: physics type and study), dimensions, phase, unit, size kind
    phase: str
    unit: str
    count: float
    seconds: float
    size: float

    @property
    def per_unit(self) -> float:
        return self.seconds / self.count


def points_of(step) -> list:
    """The Points of a solver or a physics at work: by the timers of its estimate when the run had systems of several
    sizes, else by the phases. A phase of clock 'queued' only started the work: no Point."""
    if step.kind not in (SOLVER, WORK) or not step.size:
        return []
    record = step.record
    peers = (step.method if step.kind == SOLVER else f"{step.title}, {record['study']}, {record['backend']}",
             record['dimensions'])

    def point(phase, unit, count, seconds, size):
        return Point(step, (*peers, phase, unit, step.size_kind), phase, unit, float(count), float(seconds), float(size))
    groups = [group for group in (record['estimate'] or {}).get('groups', ()) if group['step'] == step.key]
    found = []
    if step.kind == SOLVER and len({group['unknowns'] for group in groups if group['unknowns']}) > 1:
        for group in groups:
            phase = next((phase for pattern, phase in _TIMER_PHASE if pattern.search(group['timer'] or '')), None)
            counts = {item['unit']: item['measured_count'] for item in group['items'] if item['measured_count']}
            unit = next((unit for unit in ('iteration', *_FACTORISE_UNITS, 'solve') if unit in counts), None)
            if phase and unit and group['unknowns'] and group['measured_seconds']:
                found.append(point(phase, 'factorisation' if unit in _FACTORISE_UNITS else unit, counts[unit],
                                   group['measured_seconds'], group['unknowns']))
        return found
    for name, phase in step.phases.items():
        if phase['clock'] == 'queued' or not phase['seconds'] or name in (
                records.SMALL_PHASES, run_times.OTHER_PHASE, _PRECONDITIONER):
            continue
        unit, count, seconds = 'call', phase['calls'], phase['seconds']
        if name == run_times.SOLVE:   # one work, whatever the timing level told apart
            seconds += step.phases.get(_PRECONDITIONER, {}).get('seconds', 0.0)
        if name == run_times.SOLVE and step.counters.get('cg_iterations'):
            unit, count = 'iteration', step.counters['cg_iterations']
        elif name == run_times.STEP and record['tick_unit'] == 'step':
            unit, count = 'step', max(count, record['ticks'] or 0)
        found.append(point(_QUOTED.sub("'...'", name), unit, count, seconds, step.size))
    return found


# ---- the report ----
def build(times, only=None, min_run=MIN_RUN_SECONDS, top=30, against=None) -> dict:
    """times.json of a records.Times. only: 'selftest' | 'example' | 'run'; min_run: shorter runs [s] are told as one
    sum (all of them in the tables when there is no longer one); against: the Times of an earlier self-test (None: the measurement before the last one of the same file)."""
    latest = [run for run in times.latest().values() if only in (None, run['group'])]
    done = [run for run in latest if run['status'] == 'completed']
    all_short = bool(done) and all(_net_wall(run) < min_run for run in done)
    if all_short:   # tables of nothing would hide what was asked for
        asked, min_run = min_run, 0.0
    runs = [run for run in done if _net_wall(run) >= min_run]
    steps = [step for run in runs for step in steps_of(run)]
    points = [point for step in steps for point in points_of(step)]
    wall = sum(_net_wall(run) for run in runs)
    peers = _slower_than_peers(points)
    report = {'format': FORMAT, 'version': VERSION, 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
              'source': str(times.path), 'only': only, 'min_run_seconds': min_run,
              'sessions': _sessions(times, latest), 'overview': _overview(times, latest, done, runs, min_run, only),
              'tables': {
                  'solvers': _solver_table(steps, wall), 'steps': _step_table(steps, runs, wall),
                  'phases': _phase_table(steps, wall), 'largest': _largest_table(steps, peers, top),
                  'slower_than_peers': _peer_table(peers, top), 'scaling': _scaling_table(points),
                  'prices': _price_table(runs, by_item=True), 'price_kinds': _price_table(runs, by_item=False),
                  'iterations': _iteration_table(runs, steps, points),
                  'changes': _change_table(times, runs, against)},
              'curves': _curves(points)}
    if any(run['record'].get('functions') for run in runs):
        report['tables']['functions'] = _function_table(runs, top)
    report['commands'] = _commands(steps, peers, times)
    report['notes'] = _notes(times, latest, done, runs, report)
    if all_short:
        report['notes'].insert(0, f'every run is shorter than {asked:g} s (--min-run): the tables hold them all; so short '
                                  'a time is mostly set-up and scatters')
    return report


def _net_wall(run) -> float:
    return run['record']['wall_seconds'] - (run['record']['first_call'].get('imports_seconds') or 0.0)


def _sessions(times, latest) -> list:
    used = {run['session'] for run in latest}
    return [{**{key: session.get(key) for key in ('session', 'version', 'commit', 'uncommitted', 'machine', 'subset',
                                                  'timing', 'profiles')},
             'runs': sum(1 for run in latest if run['session'] == name)}
            for name, session in times.sessions.items() if name in used]


def _overview(times, latest, done, runs, min_run, only) -> dict:
    """Sums over the runs (seconds): what the tables cover, and what they leave out."""
    groups = {}
    for run in done:
        entry = groups.setdefault(run['group'], {'runs': 0, 'seconds': 0.0})
        entry['runs'] += 1
        entry['seconds'] += _net_wall(run)
    names = {(run['group'], run['name'], run['session']) for run in latest}
    tests = {(line['group'], line['name']): line for line in times.tests if only in (None, line['group'])
             and (line['group'], line['name'], line['session']) in names}
    brief_runs = [run for run in done if _net_wall(run) < min_run]
    return {'groups': {name: {'runs': entry['runs'], 'seconds': short(entry['seconds'])}
                       for name, entry in groups.items()},
            'runs': len(runs), 'seconds': short(sum(map(_net_wall, runs))),
            'short_runs': len(brief_runs), 'short_seconds': short(sum(map(_net_wall, brief_runs))),
            'not_completed': len(latest) - len(done),
            'first_imports_seconds': short(sum(run['record']['first_call'].get('imports_seconds') or 0.0
                                                for run in done)),
            'not_covered_seconds': short(sum(run['record']['not_covered_seconds'] for run in runs)),
            'check_seconds': short(sum(max(line['seconds'] - line['run_seconds'], 0.0) for line in tests.values()))}


# ---- a) where the time went ----
def _summed(entries, wall, keys) -> list:
    """Rows of [(key tuple, seconds, Step)] summed by key, largest first."""
    found = {}
    for key, seconds, step in entries:
        found.setdefault(key, []).append((seconds, step))
    rows = []
    for key, items in found.items():
        worst, step = max(items, key=lambda item: item[0])
        seconds = sum(item[0] for item in items)
        rows.append({**dict(zip(keys, key)), 'seconds': seconds, 'share': seconds / wall if wall else None,
                     'runs': len({item[1].run['key'] for item in items}), 'worst_run': step.name,
                     'worst_seconds': worst})
    return sorted(rows, key=lambda row: -row['seconds'])


_SUM_COLUMNS = ('seconds', 'share', 'runs', 'worst_run', 'worst_seconds')


def _solver_table(steps, wall) -> dict:
    rows = _summed((((step.method,), step.seconds, step) for step in steps if step.kind == SOLVER), wall, ('method',))
    for row in rows:
        own = [step for step in steps if step.method == row['method']]
        for phase in (run_times.FACTORISE, run_times.SOLVE):
            row[phase] = sum(entry['seconds'] for step in own for name, entry in step.phases.items()
                             if _phase_group(name) == phase)
        row['used_by'] = ', '.join(sorted({step.title for step in own}))
        row['clock'] = _worst_clock(entry['clock'] for step in own for entry in step.phases.values())
    return table('Solver methods', 'Seconds of every solver step, summed over the runs by method. factorise holds the '
                 'set-up of a preconditioner too.', ('method', *_SUM_COLUMNS, 'factorise', 'solve', 'clock', 'used_by'),
                 rows)


def _phase_group(name) -> str:
    """The set-up of a preconditioner counts as factorise, its use (told apart at level 'split' only) as solve."""
    if name.startswith((run_times.SET_UP, run_times.FACTORISE)):
        return run_times.FACTORISE
    return run_times.SOLVE if name == _PRECONDITIONER else name


def _worst_clock(clocks) -> str:
    return max(clocks, key=run_times.CLOCKS.index, default='exact')


def _step_table(steps, runs, wall) -> dict:
    rows = _summed((((step.title,), step.seconds, step) for step in steps), wall, ('step',))
    missing = [(run['record']['not_covered_seconds'], run) for run in runs]
    if missing:
        worst, run = max(missing, key=lambda item: item[0])
        seconds = sum(item[0] for item in missing)
        rows.append({'step': run_times.NOT_COVERED, 'seconds': seconds, 'share': seconds / wall if wall else None,
                     'runs': len(runs), 'worst_run': run_name(run), 'worst_seconds': worst})
    return table('Steps', 'Seconds of every step of the solve flow, summed over the runs by the type of the physics. '
                 'Shares are of the wall time of these runs without the first imports.', ('step', *_SUM_COLUMNS), rows)


def _phase_table(steps, wall) -> dict:
    entries, clocks = [], {}
    for step in steps:
        for name, phase in step.phases.items():
            key = (step.title, _QUOTED.sub("'...'", name))
            entries.append((key, phase['seconds'], step))
            clocks.setdefault(key, set()).add(phase['clock'])
    rows = _summed(entries, wall, ('step', 'phase'))
    for row in rows:
        row['clock'] = _worst_clock(clocks[(row['step'], row['phase'])])
    return table('Phases', "The same by phase. clock 'queued': only the time to start work on the graphics card; what it "
                 'took is in the phase that waited for it (selftest --timing split measures it).',
                 ('step', 'phase', *_SUM_COLUMNS, 'clock'), rows)


# ---- b) most to gain ----
def _slower_than_peers(points) -> list:
    """[(Point, expected seconds, number of peers)] of the Points slower than PEER_RATIO x the median time per unit and
    size of their peers: other tests, a size within PEER_WINDOW, at least PEER_COUNT."""
    groups, found = {}, []
    for point in points:
        groups.setdefault(point.group, []).append(point)
    for members in groups.values():
        if len(members) <= PEER_COUNT:
            continue
        members.sort(key=lambda point: point.size)
        sizes = np.array([point.size for point in members])
        costs = np.array([point.per_unit / point.size for point in members])
        names = np.unique([point.step.run['name'] for point in members], return_inverse=True)[1]
        for index, point in enumerate(members):
            if point.seconds < NOISE_SECONDS:
                continue
            low, high = np.searchsorted(sizes, (point.size / PEER_WINDOW, point.size * PEER_WINDOW * (1 + 1e-9)))
            others = costs[low:high][names[low:high] != names[index]]
            if others.size < PEER_COUNT:
                continue
            expected = float(np.median(others)) * point.size * point.count
            if point.seconds > PEER_RATIO * expected:
                found.append((point, expected, int(others.size)))
    return sorted(found, key=lambda item: item[1] - item[0].seconds)


def _peer_table(peers, top) -> dict:
    rows = [{'run': point.step.name, 'step': point.step.key, 'what': point.step.method or point.step.title,
             'phase': point.phase, 'unit': point.unit, 'count': point.count, 'size': point.size,
             'size_kind': point.step.size_kind, 'seconds': point.seconds, 'expected_seconds': expected,
             'ratio': point.seconds / expected, 'gain_seconds': point.seconds - expected, 'peers': count}
            for point, expected, count in peers[:top]]
    return table('Slower than their peers', f'Phases that took over {PEER_RATIO:g} times as long per unit and size as the '
                 f'median of the same method (a physics at work: of the same type and study) in at least {PEER_COUNT} '
                 f'runs of other tests with a size within a factor {PEER_WINDOW:g}. gain_seconds: what is left when it '
                 'were as fast as they are.',
                 ('run', 'step', 'what', 'phase', 'unit', 'count', 'size', 'size_kind', 'seconds', 'expected_seconds',
                  'ratio', 'gain_seconds', 'peers'), rows)


def _largest_table(steps, peers, top) -> dict:
    slower = {}
    for point, expected, _count in peers:
        slower.setdefault(id(point.step), []).append(f'{point.phase}: {point.seconds / expected:.1f} x its peers')
    rows = []
    for step in sorted(steps, key=lambda step: -step.seconds)[:top]:
        name, phase = max(step.phases.items(), key=lambda item: item[1]['seconds'])
        rows.append({'run': step.name, 'step': step.key, 'what': step.method or step.title, 'seconds': step.seconds,
                     'share_of_run': step.seconds / _net_wall(step.run), 'size': step.size, 'size_kind': step.size_kind,
                     'main_phase': name, 'phase_share': phase['seconds'] / step.seconds if step.seconds else None,
                     'remark': '; '.join(slower.get(id(step), ()))})
    return table('Largest steps', 'The single steps that took the longest.',
                 ('run', 'step', 'what', 'seconds', 'share_of_run', 'size', 'size_kind', 'main_phase', 'phase_share',
                  'remark'), rows)


# ---- c) growth with the size ----
def _by_method(points) -> dict:
    """{(what, dimensions, phase, unit, size kind): Points}, those of NOISE_SECONDS / 10 or more."""
    groups = {}
    for point in points:
        if point.seconds >= NOISE_SECONDS / 10:
            groups.setdefault(point.group, []).append(point)
    return groups


def _exponent(sizes, values):
    """(exponent, residual factor) of a power law, None without FIT_POINTS sizes over a factor FIT_SPREAD: the median
    slope of all pairs of points that are a factor 2 apart (an odd run does not turn it)."""
    x, y = np.log(np.asarray(sizes, dtype=float)), np.log(np.asarray(values, dtype=float))
    if np.unique(x).size < FIT_POINTS or np.ptp(x) < np.log(FIT_SPREAD):
        return None
    if x.size > 400:   # pairs grow with the square
        kept = np.unique(np.linspace(0, x.size - 1, 400).astype(int))
        order = np.argsort(x)[kept]
        x, y = x[order], y[order]
    first, second = np.triu_indices(x.size, 1)
    apart = np.abs(x[second] - x[first]) >= np.log(2.0)
    slope = float(np.median((y[second] - y[first])[apart] / (x[second] - x[first])[apart]))
    rest = y - slope * x
    return slope, float(np.exp(1.4826 * np.median(np.abs(rest - np.median(rest)))))


def _scaling_table(points) -> dict:
    rows = []
    for (what, dimensions, phase, unit, size_kind), members in _by_method(points).items():
        sizes = [point.size for point in members]
        largest = max(members, key=lambda point: point.size)
        fit = _exponent(sizes, [point.per_unit for point in members])
        memory = [(point.size, _memory(point.step)) for point in members if _memory(point.step)]
        memory_fit = _exponent(*zip(*memory)) if memory else None
        rows.append({'what': what, 'dimensions': dimensions, 'phase': phase, 'unit': unit, 'size_kind': size_kind,
                     'points': len(members), 'smallest': min(sizes), 'largest': max(sizes),
                     'exponent': fit and fit[0], 'scatter': fit and fit[1], 'seconds_at_largest': largest.per_unit,
                     'seconds': sum(point.seconds for point in members),
                     'memory_exponent': memory_fit and memory_fit[0],
                     'bytes_per_size': statistics.median(value / size for size, value in memory) if memory else None})
    rows.sort(key=lambda row: -row['seconds'])
    return table('Growth with the size', f'Seconds per unit (one iteration, factorisation call, time step) against the '
                 f'size: time ~ size^exponent, only from {FIT_POINTS} sizes or more over a factor {FIT_SPREAD:g}; scatter: '
                 'the typical factor between a run and that law. The runs differ in more than their size. memory: of the '
                 'factors (counted by the solver) or the peak of the step on the graphics card.',
                 ('what', 'dimensions', 'phase', 'unit', 'size_kind', 'points', 'smallest', 'largest', 'exponent',
                  'scatter', 'seconds_at_largest', 'seconds', 'memory_exponent', 'bytes_per_size'), rows)


def _memory(step):
    """Bytes of a solver step: its factors or hierarchy as the solver counted them, else its peak on the device."""
    counted = [value for name, value in step.counters.items() if name.endswith('_bytes')]
    return max(counted, default=None) or step.record['steps'][step.key].get('device_peak_bytes')


def _curves(points, most=12) -> list:
    """[{what, phase, unit, size_kind, dimensions, sizes, seconds_per_unit, runs}] of the methods with the most seconds."""
    groups = [(key, members) for key, members in _by_method(points).items()
              if len({point.size for point in members}) >= 3]
    groups.sort(key=lambda item: -sum(point.seconds for point in item[1]))
    found = []
    for (what, dimensions, phase, unit, size_kind), members in groups[:most]:
        members = sorted(members, key=lambda point: point.size)
        found.append({'what': what, 'dimensions': dimensions, 'phase': phase, 'unit': unit, 'size_kind': size_kind,
                      'sizes': [point.size for point in members],
                      'seconds_per_unit': [short(point.per_unit) for point in members],
                      'runs': [point.step.name for point in members]})
    return found


# ---- d) prices ----
def _price_table(runs, by_item) -> dict:
    """measured / estimated seconds at the measured counts, per timer of the program: by_item: what the timer covers;
    else by the price of the machine profile that makes up most of its estimate."""
    found = {}
    for run in runs:
        estimate = run['record']['estimate']
        for group in (estimate or {}).get('groups', ()):
            measured, estimated = group['measured_seconds'], group['estimated_seconds']
            if not measured or not estimated or max(measured, estimated) < NOISE_SECONDS / 10:
                continue
            if any(item['measured_count'] is None and item['count_kind'] != 'exact' for item in group['items']):
                continue   # the count is a guess: the ratio would judge that, not the price
            if group['step'] is None and estimate['not_estimated']:
                continue   # the rest of the study holds work that has no recipe
            main = max(group['items'], key=lambda item: item['estimated_seconds'])
            if by_item:
                items = sorted(group['items'], key=lambda item: -item['estimated_seconds'])
                key = (' + '.join(dict.fromkeys(_plain_item(item['label']) for item in items[:3])),
                       estimate['profile']['backend'])
            else:
                key = (main['dearest_price'] or 'not told', estimate['profile']['backend'])
            found.setdefault(key, []).append((measured, estimated, run, main['dearest_price']))
    rows = []
    for (name, backend), items in found.items():
        ratios = np.array([measured / estimated for measured, estimated, _run, _price in items])
        low, median, high = (float(value) for value in np.quantile(ratios, (0.1, 0.5, 0.9)))
        farthest = int(np.argmax(np.abs(np.log(ratios / median))))
        rows.append({('item' if by_item else 'price'): name, 'backend': backend,
                     'runs': len({item[2]['key'] for item in items}),
                     'measured_seconds': sum(item[0] for item in items), 'estimated_seconds': sum(item[1] for item in items),
                     'ratio': median, 'ratio_low': low, 'ratio_high': high,
                     'within_band': float(np.mean((ratios >= 1 / PRICE_BAND) & (ratios <= PRICE_BAND))),
                     'band_needed': max(high, 1 / low), 'band_when_corrected': max(high / median, median / low),
                     'farthest_run': run_name(items[farthest][2]), 'farthest_ratio': float(ratios[farthest]),
                     'price': name if not by_item else ', '.join(sorted({item[3] for item in items if item[3]}))})
    rows.sort(key=lambda row: -abs(row['measured_seconds'] - row['estimated_seconds']))
    columns = ('backend', 'runs', 'measured_seconds', 'estimated_seconds', 'ratio', 'ratio_low', 'ratio_high',
               'within_band', 'band_needed', 'band_when_corrected', 'farthest_run', 'farthest_ratio')
    note = ('Measured over estimated seconds at the counts the run counted, so it judges the price of a unit, not the '
            f'guess of a count: median, and the range of 8 of 10 runs. within_band: share within {PRICE_BAND:g} either way '
            '(PRICE_BAND). band_needed: the band that 8 of 10 runs would need as the prices are, band_when_corrected: '
            'after multiplying the price by the ratio.')
    if by_item:
        return table('Prices by work item', note, ('item', *columns, 'price'), rows)
    return table('Prices of the machine profile', note + ' A timer covers several items: it is booked on the price that '
                 'makes up most of it.', ('price', *columns), rows)


def _plain_item(label) -> str:
    """A run-time item without the names of a model: "physics 'heat': CG iterations" -> 'CG iterations'."""
    return _QUOTED.sub("'...'", re.sub(r"^physics '[^']*': ", '', label))


# ---- e) iterations ----
def _iteration_table(runs, steps, points) -> dict:
    rows = []

    def add(step, finding, value, typical=None):
        rows.append({'run': step.name, 'step': step.key, 'what': step.method or step.title, 'finding': finding,
                     'value': value, 'typical': typical, 'seconds': step.seconds})
    per_solve, set_up = {}, {}
    for step in steps:
        solves = step.counters.get('solves')
        if step.kind == SOLVER and step.counters.get('cg_iterations') and solves:
            per_solve.setdefault(step.method, []).append((step.counters['cg_iterations'] / solves, step))
    for members in per_solve.values():
        for value, step in members:
            others = [other for other, peer in members if peer.run['name'] != step.run['name']]
            typical = statistics.median(others) if len(others) >= PEER_COUNT else None
            if value > max(100.0, 4.0 * (typical or 100.0)):
                add(step, 'iterations per solve', value, typical)
    for step in steps:
        counters = step.counters
        failed = sum(value for name, value in counters.items() if 'unconverged' in name and isinstance(value, (int, float)))
        if failed:
            add(step, 'solves that did not converge', failed)
        if step.kind != SOLVER or step.seconds < NOISE_SECONDS:
            continue
        by_phase = {}
        for name, phase in step.phases.items():
            by_phase[_phase_group(name)] = by_phase.get(_phase_group(name), 0.0) + phase['seconds']
        share = by_phase.get(run_times.FACTORISE, 0.0) / step.seconds
        factorizations = counters.get('factorizations') or 0
        solves = counters.get('solves') or counters.get('factor_solves') or 0
        if factorizations >= 5 and share > 0.5 and solves <= 1.5 * factorizations:
            add(step, 'a new factorisation for nearly every solve', factorizations)
        elif counters.get('cg_iterations') and share > 0.7:
            set_up.setdefault(step.method, []).append((step.seconds * share, share, step))
    for members in set_up.values():
        _seconds, share, step = max(members, key=lambda item: item[0])
        add(step, f'share of the set-up of the preconditioner; over 0.7 in {_runs(len(members))}', share)
    limit = 0.10   # as the solve flow marks it: model.flow_times.NOT_COVERED_LIMIT
    for run in runs:
        share = run['record']['not_covered_seconds'] / run['record']['wall_seconds']
        if share > limit:
            rows.append({'run': run_name(run), 'step': run_times.NOT_COVERED, 'what': 'a gap in the clocks',
                         'finding': 'share of the run in no step', 'value': share, 'typical': None,
                         'seconds': run['record']['not_covered_seconds']})
    rows.sort(key=lambda row: -row['seconds'])
    return table('Iterations and set-up', 'Solves that did not converge, over 100 iterations per solve and 4 times those of '
                 'the same method in other tests, factorisations that are hardly used twice, set-up that takes most of an '
                 'iterative solver, and time that no step covers.',
                 ('run', 'step', 'what', 'finding', 'value', 'typical', 'seconds'), rows)


# ---- f) against an earlier run ----
def _earlier(times, runs, against) -> tuple:
    """({key: earlier run line}, sessions they are of) for the runs."""
    if against is not None:
        return against.latest(), against.sessions
    found = {}
    current = {run['key']: run for run in runs}
    for line in times.runs:   # oldest first: the last one before the current measurement stays
        if line['key'] in current and line is not current[line['key']]:
            found[line['key']] = line
    return found, times.sessions


def _change_table(times, runs, against) -> dict:
    earlier, sessions = _earlier(times, runs, against)
    pairs = [(run, earlier[run['key']]) for run in runs
             if run['key'] in earlier and earlier[run['key']]['status'] == 'completed']
    entries = []
    for run, before in pairs:
        old = {step.key: step for step in steps_of(before)}
        new = {step.key: step for step in steps_of(run)}
        entries.append((run, 'whole run', '', _net_wall(before), _net_wall(run), None, None))
        for key in dict.fromkeys((*old, *new)):
            first, second = old.get(key), new.get(key)
            shown = second or first
            entries.append((run, key, shown.method or shown.title, first.seconds if first else 0.0,
                            second.seconds if second else 0.0, iterations_of(first), iterations_of(second)))
    logs = [np.log(entry[4] / entry[3]) for entry in entries if entry[1] != 'whole run'
            and min(entry[3], entry[4]) >= NOISE_SECONDS]
    overall = float(np.median(logs)) if logs else 0.0
    spread = 1.4826 * float(np.median(np.abs(np.array(logs) - overall))) if logs else 0.0
    band = max(CHANGE_BAND, float(np.exp(3.0 * spread)))
    rows = []
    for run, key, what, before, after, count_before, count in entries:
        ratio = after / before if before > 0.0 else None
        counted = count_before != count and max(count or 0, count_before or 0) > 1.1 * min(count or 0, count_before or 0)
        slower = ratio is None or ratio > band
        if (abs(after - before) >= NOISE_SECONDS and (slower or ratio < 1.0 / band)) or counted:
            rows.append({'run': run_name(run), 'step': key, 'what': what, 'seconds_before': before, 'seconds': after,
                         'difference': after - before, 'ratio': ratio,
                         'verdict': 'slower' if slower and after > before else 'faster' if ratio is not None
                         and ratio < 1.0 / band else 'other iterations',
                         'iterations_before': count_before, 'iterations': count})
    rows.sort(key=lambda row: -abs(row['difference']))
    result = table('Changes since an earlier run', '', ('run', 'step', 'what', 'seconds_before', 'seconds', 'difference',
                                                        'ratio', 'verdict', 'iterations_before', 'iterations'), rows)
    names = list(dict.fromkeys(line['session'] for _run, line in pairs))
    result.update(compared_runs=len(pairs), only_now=len(runs) - len(pairs), noise_ratio=short(band),
                  overall_ratio=short(float(np.exp(overall))) if logs else None,
                  against=[{key: sessions[name].get(key) for key in ('session', 'version', 'commit', 'machine', 'timing')}
                           for name in names],
                  differences=_session_differences([times.sessions[name] for name in
                                                    dict.fromkeys(run['session'] for run, _line in pairs)],
                                                   [sessions[name] for name in names]))
    if pairs:
        result['note'] = (f'{len(pairs)} runs that both have. A step counts as slower or faster from a ratio of {band:.2f} '
                          f'({CHANGE_BAND:g}, or three times the scatter of all steps) and {NOISE_SECONDS:g} s on. All steps '
                          f'together: {np.exp(overall):.2f} times the time before. One run each: repeat what matters. '
                          + ' '.join(result['differences']))
    else:
        result['note'] = 'No earlier measurement of these runs (--against FOLDER names one).'
    return result


def iterations_of(step):
    if step is None:
        return None
    return next((step.counters[name] for name in _ITERATIONS if step.counters.get(name)), None)


def _session_differences(now, before) -> list:
    """What makes the times of two groups of sessions hard to compare, one sentence each."""
    found = []

    def values(sessions, read):
        return sorted({str(read(session)) for session in sessions})
    for name, read in (('processor', lambda session: session['machine'].get('cpu')),
                       ('graphics card', lambda session: session['machine'].get('gpu')),
                       ('threads', lambda session: session['machine'].get('threads')),
                       ('timing level', lambda session: session['timing'])):
        old, new = values(before, read), values(now, read)
        if old != new:
            found.append(f"Other {name}: {', '.join(old)} before, {', '.join(new)} now"
                         + (': only the ratios between the steps mean something.' if name != 'timing level' else '.'))
    for package in ('numpy', 'scipy', 'cupy', 'numba', 'nvmath', 'pydiso', 'mumps'):
        old, new = (values(sessions, lambda session: (session.get('environment') or {}).get(package))
                    for sessions in (before, now))
        if old != new:
            found.append(f"Other {package}: {', '.join(old)} before, {', '.join(new)} now.")
    slow = [any((session.get('environment') or {}).get('call_trace') != QUICK_TRACE and session.get('subset') is not None
                for session in sessions) for sessions in (before, now)]
    if slow[0] != slow[1]:   # a session without a subset is a folder of plain runs
        found.append(f"The self-test {'before' if slow[0] else 'now'} was told every call of a function: its Python steps "
                     '(model checks, set-up) ran up to 1.7 times slower, solvers up to 1.1 times.')
    return found


# ---- functions ----
def _function_table(runs, top) -> dict:
    found = {}
    for run in runs:
        for key, entry in run['record'].get('functions', {}).items():
            if key == 'whole run':   # the sum of the others
                continue
            for where, name, calls, own, cumulative, *_more in entry['rows']:
                row = found.setdefault((where, name), {'where': where, 'function': name, 'calls': 0, 'own_seconds': 0.0,
                                                       'seconds': 0.0, 'runs': set()})
                row['calls'] += calls
                row['own_seconds'] += own
                row['seconds'] += cumulative
                row['runs'].add(run['key'])
    rows = sorted(found.values(), key=lambda row: -row['own_seconds'])[:top]
    return table('Functions', f'Functions by their own time, summed over the {records.FUNCTION_ROWS} largest of every step '
                 '(selftest --timing functions; the clock itself makes many small calls look slower).',
                 ('where', 'function', 'calls', 'own_seconds', 'seconds', 'runs'),
                 [{**row, 'runs': len(row['runs'])} for row in rows])


# ---- what to do next ----
def _commands(steps, peers, times) -> list:
    """The commands that look closer at the steps with most to gain (compare for a solver, the function table for a
    physics at work): first those slower than their peers, then the largest, COMMANDS_PER_METHOD of one method."""
    from .output import quoted
    found, chosen, per_method = [], set(), {}
    slower = [point.step for point, _expected, _count in peers[:TOP_COMMANDS // 3]]
    largest = sorted((step for step in steps if step.kind in (SOLVER, WORK)), key=lambda step: -step.seconds)
    for why, step in [*(('slower than its peers', step) for step in slower),
                      *(('among the largest', step) for step in largest)]:
        if len(found) == TOP_COMMANDS:
            break
        model, method = step.run['model'], step.method or step.title
        if model is None or id(step) in chosen or per_method.get(method, 0) == COMMANDS_PER_METHOD:
            continue
        chosen.add(id(step))
        per_method[method] = per_method.get(method, 0) + 1
        get_model = None
        if step.run['group'] == records.SELFTEST and not Path(model).is_file():
            name, parts = step.run['name'], Path(model).parts
            if name in parts:   # the report folder was moved or is read from elsewhere: the file belongs into it
                model = times.path.parent.joinpath(*parts[parts.index(name):])
            if not Path(model).is_file():
                get_model = f'python -m open_sol selftest {name} --out {quoted(times.path.parent)}'
        command = (f'python -m open_sol compare {quoted(model)} --step {step.key}' if step.kind == SOLVER else
                   f'python -m open_sol run {quoted(model)} --timing functions')
        found.append({'run': step.name, 'step': step.key, 'seconds': short(step.seconds), 'why': why, 'command': command,
                      'get_model': get_model})
    return found


def _runs(count) -> str:
    return f'{count} run' if count == 1 else f'{count} runs'


def _notes(times, latest, done, runs, report) -> list:
    overview, sessions = report['overview'], report['sessions']
    notes = list(times.notes)
    if overview['short_runs']:
        notes.append(f"{_runs(overview['short_runs'])} under {report['min_run_seconds']:g} s not in the tables "
                     f"({overview['short_seconds']:g} s in all, mostly set-up); --min-run 0 counts them too.")
    if overview['not_completed']:
        notes.append(f"{_runs(overview['not_completed'])} did not complete: left out.")
    if len(done) > len({run['name'] for run in done}) or len(runs) > 1:
        notes.append('Every run was timed once: a single time may be off by a quarter and more. Trust sums and what many '
                     'runs show, and repeat a single run before acting on it.')
    if any(run['position'] for run in runs):
        notes.append('The runs of a self-test share one process: only the first ones load libraries and compile kernels. '
                     'Loading is told apart (first_imports_seconds), compiling is in the step that asked for it.')
    if times.reused:
        kept = sum(1 for run in latest if run['name'] in set(times.reused))
        notes.append(f'{_runs(kept)} of tests that the last self-test did not run again: with the times of the day in the '
                     'column measured of times.csv.')
    for key, name in (('version', 'versions of open_sol'), ('commit', 'commits'), ('timing', 'timing levels')):
        found = list(dict.fromkeys(str(session[key]) for session in sessions))
        if len(found) > 1:
            notes.append(f"The runs are of several {name}: {', '.join(found)}.")
    machines = list(dict.fromkeys(str(session['machine']) for session in sessions))
    if len(machines) > 1:
        notes.append('The runs are of several machines or thread limits: their times do not add up to anything of one.')
    unpriced = sum(1 for run in runs if run['record']['estimate'] is None)
    if unpriced:
        notes.append(f'{_runs(unpriced)} without estimate (no machine profile: python -m open_sol profile): their solver '
                     'sizes are cells instead of unknowns, and the price tables do not count them.')
    queued = sum(phase['seconds'] for step in map(steps_of, runs) for item in step for phase in item.phases.values()
                 if phase['clock'] == 'queued')
    if queued > 0.01 * (overview['seconds'] or 0.0):
        notes.append(f"{queued:.3g} s are the time to start work on the graphics card, not to do it (clock queued).")
    return notes
