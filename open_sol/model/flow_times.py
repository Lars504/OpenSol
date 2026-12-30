"""Measured times of a run in the solve flow (model.solve_flow): the summary's 'run_times' record (core.run_times: every
box timed by its own clock, all of them adding up to the wall time) placed on the boxes, read per box, phase and pass,
compared with the estimate at the counts the run counted, and written out as rows (save). Nothing is scaled: a time
shown here was measured where it is shown, or it is an estimate and says so. CPU, GUI-thread safe."""
import csv
import io
import json
import re
from dataclasses import dataclass

from ..core import run_times
from ..core.time_estimate import UNIT_RATIO_BAND, format_seconds

NOT_COVERED_LIMIT = 0.10   # share of the wall time in no box above which the chart marks it (a gap in the clocks)
_LOOP_PREFIX = 'loop:'
# phase of a solver's box that does the work of a run-time item: by the timer its recipe names, else by its unit
_COUNTER_PHASES = ((re.compile(r'(factor|factorize|shift_factor)_seconds$'), run_times.FACTORISE),
                   (re.compile(r'^eigen_seconds$'), run_times.SEARCH),
                   (re.compile(r'(solve|shift)_seconds$'), run_times.SOLVE))
_UNIT_PHASES = {'factorisation': run_times.FACTORISE, 'plan': run_times.FACTORISE, 'setup': run_times.FACTORISE,
                'solve': run_times.SOLVE, 'iteration': run_times.SOLVE, 'refinement': run_times.SOLVE,
                'sweep': run_times.SOLVE, 'shift': run_times.SOLVE, 'application': run_times.SEARCH,
                'step': run_times.STEP}
WHOLE_BOX = 'whole box'   # phase of the row with a box's sum (time_rows)
_TICK_UNITS = ('step', 'iteration', 'wavelength', 'frequency')   # summary tick_unit a time per tick is told for


@dataclass(frozen=True)
class SharedTime:
    """Time of a loop that steps several physics together (run_times.loop_step), shown at each of them, counted once:
    the names of the physics and the loop's phases."""
    physics: tuple
    phases: tuple

    @property
    def seconds(self) -> float:
        return sum(record['seconds'] for _name, record in self.phases)


@dataclass(frozen=True)
class RunView:
    """The run_times record of the run the chart shows (SolveFlow.run), with what the summary says besides: status,
    message, ticks and their unit."""
    record: dict
    status: str = 'completed'
    message: str = ''
    ticks: int = 0
    tick_unit: str = 'step'

    @property
    def wall_seconds(self) -> float:
        return self.record['wall_seconds']

    @property
    def not_covered_share(self) -> float:
        return self.share(self.record['not_covered_seconds'])

    @property
    def level(self) -> str:
        return self.record['level']

    @property
    def host_memory(self):
        """{baseline_bytes, peak_bytes, method} of the whole program, None when it was not measured."""
        return (self.record.get('memory') or {}).get('host')

    @property
    def shared(self) -> tuple:
        """SharedTime of every loop of the run, each once."""
        return tuple(_shared_time(key, entry) for key, entry in self.record['steps'].items()
                     if key.startswith(_LOOP_PREFIX))

    @property
    def build_solver_seconds(self) -> float:
        """Solver work the build did (a factorisation of a constant matrix): counted in the solvers' boxes only."""
        return sum(phase['build_seconds'] for key, entry in self.record['steps'].items() if key.startswith('solver:')
                   for phase in entry['phases'].values())

    def share(self, seconds) -> float:
        """seconds / wall time (0 without any)."""
        return float(seconds) / self.wall_seconds if self.wall_seconds > 0.0 else 0.0

    def per_tick(self, step):
        """(seconds per tick of the study, tick unit) of a box in the study, None for a box of the build or a study
        that counts something else than steps of its loop."""
        if not self.ticks or self.tick_unit not in _TICK_UNITS or step.kind not in ('physics_work', 'solver'):
            return None
        seconds = sum(record['seconds'] - record['build_seconds'] for _name, record in step.timed_phases)
        return (seconds / self.ticks, self.tick_unit) if seconds > 0.0 else None

    def pass_seconds(self, key=None) -> tuple:
        """((label, number of runs, seconds), ...) of the passes: of the box `key`, None: of the whole pass."""
        return tuple((entry['label'], entry['runs'], entry['seconds'] if key is None else entry['steps'].get(key, 0.0))
                     for entry in self.record['passes'])

    def functions_of(self, key):
        """The function table of a box (run_times.NOT_COVERED: of the time in no box, WHOLE_RUN: of all together), None
        without one."""
        return (self.record.get('functions') or {}).get(key)


def _shared_time(key, entry) -> SharedTime:
    return SharedTime(tuple(key[len(_LOOP_PREFIX):].split('+')), tuple(entry['phases'].items()))


def percent(share) -> str:
    """'12 %', 'under 1 %' for a small part."""
    return f'{100.0 * share:.0f} %' if share >= 0.0095 or share == 0.0 else 'under 1 %'


def run_view(study_summary):
    """RunView of a run summary (or of the summary of a failed run: status, message, run_times), None when it holds no
    run times (written before they were kept); ValueError for a record that breaks a rule."""
    record = study_summary.get('run_times') if isinstance(study_summary, dict) else None
    if not record:
        return None
    run_times.check(record)
    return RunView(record, str(study_summary.get('status') or 'completed'), str(study_summary.get('message') or ''),
                   int(study_summary.get('ticks') or 0), str(study_summary.get('tick_unit') or 'step'))


def place_run_times(run, steps, target) -> None:
    """Put the phases of the record on the box dicts `steps` (model.solve_flow _Builder; target(key): the dict of a
    key, making the 'unplaced' box on first use): FlowStep timed_phases, shared_time, device_peak_bytes."""
    for key, entry in run.record['steps'].items():
        if key.startswith(_LOOP_PREFIX):
            shared = _shared_time(key, entry)
            for name, step in steps.items():
                if step['kind'] in ('physics_work', 'solver') and name.split(':')[1] in shared.physics:
                    step['shared_time'] = shared
        elif key in steps and key != run_times.UNPLACED_STEP:
            steps[key]['timed_phases'] = tuple(entry['phases'].items())
        else:   # a box this chart does not have: shown, never dropped
            unplaced = target(run_times.UNPLACED_STEP)
            unplaced['timed_phases'] = (*unplaced['timed_phases'], *(
                (name if key == run_times.UNPLACED_STEP else f'{key}: {name}', phase)
                for name, phase in entry['phases'].items()))
    for key, entry in ((run.record.get('memory') or {}).get('steps') or {}).items():
        if key in steps and entry.get('device_peak_bytes') is not None:
            steps[key]['device_peak_bytes'] = int(entry['device_peak_bytes'])


def counts_only(records) -> dict:
    """One time_check item record of the passes' records [(pass label, record)] with the counts alone: its seconds are
    its group's scaled by the estimate, which a run with run times does not need."""
    counts = [record.get('measured_count') for _label, record in records]
    predicted = sum(float(record.get('predicted_count') or 0.0) for _label, record in records)
    count = None if any(value is None for value in counts) else float(sum(counts))
    first = records[0][1]
    return {'label': first.get('label'), 'unit': first.get('unit'), 'count_kind': first.get('count_kind'),
            'predicted_count': predicted, 'measured_count': count,
            'count_ratio': count / predicted if count is not None and predicted > 0 else None,
            'repeats': tuple((label, value, None) for (label, _record), value in zip(records, counts))
            if len(records) > 1 else ()}


# ---- estimate beside measurement ----
def rough_seconds(seconds) -> str:
    """format_seconds to two digits: an end of a rough range."""
    number, _, unit = format_seconds(seconds).partition(' ')
    if not unit:
        return number
    value = float(number)
    return f'{value:.2g} {unit}' if value < 99.5 else f'{value:.0f} {unit}'


def entry_phase(entry) -> str:
    """The phase of a solver's box a TimeEntry's work is timed in."""
    counter = str((tuple(entry.item.seconds_counter or ()) or ('',))[-1])
    for pattern, phase in _COUNTER_PHASES:
        if pattern.search(counter):
            return phase
    if entry.item.unit == 'iteration' and any(str(part).startswith('eigen_') for part in entry.item.counter or ()):
        return run_times.SEARCH
    return _UNIT_PHASES.get(entry.item.unit, '')


def seconds_range(entries, price_band) -> tuple:
    """(low, guess, high) seconds of TimeEntries over the whole run: the spread of their counts times the price band."""
    low = guess = high = 0.0
    for entry in entries:
        counts = entry.item.counts()
        guess += entry.seconds
        low += entry.seconds * (counts[0] / counts[1] if counts[1] else 1.0)
        high += entry.seconds * (counts[2] / counts[1] if counts[1] else 1.0)
    return low / price_band, guess, high * price_band


@dataclass(frozen=True)
class PhaseEstimate:
    """The estimate of one timed phase: its TimeEntries, their seconds at the counts the run counted (None: a count is
    neither counted nor exact) and measured / estimated seconds at those counts; covers: the timed phases it stands
    for, the solves of an eigenvalue search too when the estimate does not separate them."""
    entries: tuple
    counted_seconds: float | None = None
    ratio: float | None = None
    covers: tuple = ()

    @property
    def off(self) -> bool:
        """Whether the measured time is outside the band an estimate is good to."""
        return self.ratio is not None and not UNIT_RATIO_BAND[0] <= self.ratio <= UNIT_RATIO_BAND[1]


def phase_estimates(step, compare=True) -> tuple:
    """({phase name: PhaseEstimate}, entries without a timed phase of their own) of a timed box: a solver's items by
    entry_phase, the items of any other box against all its phases together (key None). compare False, or a time that
    only covers starting the work (clock 'queued'): no ratio."""
    phases, rest = {}, []
    names = dict(step.timed_phases)
    for entry in step.time:
        name = entry_phase(entry) if step.kind == 'solver' else None
        if step.kind == 'solver' and name not in names:
            rest.append(entry)
        else:
            phases.setdefault(name, []).append(entry)
    found = {}
    for name, entries in phases.items():
        covers = tuple(names) if name is None else (name,)
        if name == run_times.SEARCH and run_times.SOLVE in names and run_times.SOLVE not in phases:
            covers += (run_times.SOLVE,)
        if name == run_times.SOLVE and run_times.PRECONDITIONER in names:   # apart at level 'split' only
            covers += (run_times.PRECONDITIONER,)
        records = [names[covered] for covered in covers]
        seconds = sum(record['seconds'] for record in records)
        counted = _counted_seconds(entries) if compare else None
        honest = all(record['clock'] != 'queued' for record in records)
        found[name] = PhaseEstimate(tuple(entries), counted,
                                    seconds / counted if honest and counted and seconds > 0.0 else None, covers)
    return found, tuple(rest)


def _counted_seconds(entries):
    """Estimated seconds of the entries at the counts of the run."""
    total = 0.0
    for entry in entries:
        if entry.measured_count is None:
            if entry.item.count_kind != 'exact':
                return None
            total += entry.seconds
        else:
            per_unit = entry.seconds / entry.count if entry.count > 0 else entry.item.seconds_per_unit or 0.0
            total += float(entry.measured_count) * per_unit
    return total


# ---- what the solvers recorded ----
def solver_counters(study_summary, physics, role=None) -> dict:
    """The counters a solver (role None: the physics itself) left in the run summary, one level flat; {} without."""
    record = ((study_summary or {}).get('solvers') or {}).get(physics) or {}
    if role is not None:
        record = (record.get('roles') or {}).get(role) or {}
    flat = {}
    for name, value in (record.get('counters') or {}).items():
        if isinstance(value, dict):   # the coarse solver of a two-level method keeps its own
            flat.update({f'{name}_{inner}': inner_value for inner, inner_value in value.items()
                         if not isinstance(inner_value, (dict, list))})
        elif not isinstance(value, list):
            flat[name] = value
    return flat


# ---- saving ----
_COLUMNS = ('box', 'title', 'phase', 'clock', 'calls', 'seconds', 'seconds_per_call', 'build_seconds',
            'cpu_seconds', 'wait_seconds', 'estimated_seconds', 'estimated_low', 'estimated_high', 'estimated_bytes',
            'measured_bytes')


def time_rows(flow) -> list:
    """One dict (_COLUMNS) per box and phase of the run, most expensive box first, the uncovered time last; a box's sum
    is the row with phase WHOLE_BOX. ValueError without run times."""
    run = flow.run
    if run is None:
        raise ValueError('there are no times to save: Compute this model first (a run of an earlier version kept none)')
    rows = []

    def row(box, title, phase, record, estimate=None, **more):
        rows.append({**dict.fromkeys(_COLUMNS), 'box': box, 'title': title, 'phase': phase, 'clock': record.get('clock'),
                     'calls': record.get('calls'), 'seconds': record['seconds'],
                     'seconds_per_call': record['seconds'] / record['calls'] if record.get('calls') else None,
                     **{name: record.get(name) for name in ('build_seconds', 'cpu_seconds', 'wait_seconds')},
                     **dict(zip(('estimated_low', 'estimated_seconds', 'estimated_high'), estimate or ())), **more})
    for step in sorted(flow.steps, key=lambda step: -(step.measured_seconds or 0.0)):
        if not step.timed_phases and not step.time:
            continue
        estimates, _rest = phase_estimates(step)
        records = dict(step.timed_phases)
        row(step.key, f'{step.title} ({step.subtitle})' if step.subtitle else step.title, WHOLE_BOX,
            {'seconds': step.measured_seconds, 'build_seconds': sum(item['build_seconds'] for item in records.values())}
            if records else {'seconds': None},
            seconds_range(step.time, flow.price_band) if step.time else None,
            estimated_bytes=step.peak_bytes, measured_bytes=step.measured_pool_bytes)
        for name, record in step.timed_phases:
            found = estimates.get(name)
            row(step.key, step.title, name, record,
                seconds_range(found.entries, flow.price_band) if found is not None else None)
    for shared in run.shared:
        for name, record in shared.phases:
            row(_LOOP_PREFIX + '+'.join(shared.physics), 'stepped together', name, record)
    row(run_times.NOT_COVERED, run_times.NOT_COVERED, WHOLE_BOX, {'seconds': run.record['not_covered_seconds']})
    return rows


def times_file(flow, suffix) -> str:
    """The text of a times file: '.csv' the rows, '.json' the rows and the whole record."""
    rows = time_rows(flow)
    if suffix == '.csv':
        text = io.StringIO()
        writer = csv.DictWriter(text, _COLUMNS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        return text.getvalue()
    if suffix == '.json':
        return json.dumps({'status': flow.run.status, 'message': flow.run.message, 'ticks': flow.run.ticks,
                           'tick_unit': flow.run.tick_unit, 'rows': rows, 'run_times': flow.run.record}, indent=1)
    raise ValueError(f"save the times as .json or .csv, not {suffix or 'a file without suffix'}")
