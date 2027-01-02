"""Several starts of a shape search (settings starts and start_seed of the optimization study): the start shapes spread
over the bounds, the loop over them that keeps the best, the record of every start and its table, and the parameters
that end on a bound."""
import numpy as np

from ..core.gpu_memory import is_out_of_memory
from ..core.memory_shortage import MemoryRefusedError
from .study import Cancelled, LogEvent

_ON_BOUND = 1e-6   # a position between the bounds (0 .. 1) this close to an end lies on it


def start_positions(count, n_variables, seed) -> np.ndarray:
    """(count, n_variables) positions in (0, 1), a Latin hypercube: every parameter has one value in each of count equal
    parts of its range, in random order (numpy's default generator at seed)."""
    generator = np.random.default_rng(seed)
    strata = np.column_stack([generator.permutation(count) for _ in range(n_variables)])
    return (strata + generator.random((count, n_variables))) / count


def shape_labels(regions) -> list:
    """Per region the names of its shape parameters ([] for a density region); a name that several regions vary, each
    with a value of its own, is told apart by ' (region 2)'."""
    shapes = [list(region.map.outline.names) if region.has_outline else [] for region in regions]
    every = [name for names in shapes for name in names]
    return [[name if every.count(name) == 1 else f'{name} (region {number})' for name in names]
            for number, names in enumerate(shapes, 1)]


def _number(value) -> str:
    return f'{value:.6g}'


class ShapeStarts:
    """The starts of one run of a study_optimization._DesignProblem: the present values first, then count - 1 points
    spread over the bounds of the shape parameters (density regions always start from their initial density)."""

    def __init__(self, problem, count, seed, emit):
        self.problem, self.count, self.seed, self.emit = problem, int(count), int(seed), emit
        self.labels = shape_labels(problem.regions)
        self.records, self.best = [], None        # best: index of the best start
        self._histories = []                      # per start, per region: (history, position_history or None)
        if self.count > 1 and not any(self.labels):
            raise ValueError('starts > 1 needs a shape_region: other design regions start from their initial density')

    def _start_designs(self) -> list:
        first = self.problem.initial_densities()
        designs = [first]
        if self.count > 1:
            shapes = np.concatenate([np.full(part.stop - part.start, region.has_outline)
                                     for region, part in self.problem.region_slices()])
            for positions in start_positions(self.count - 1, int(shapes.sum()), self.seed):
                design = first.copy()
                design[shapes] = positions
                designs.append(design)
        return designs

    def _values(self, densities) -> dict:
        """{label: value} of the shape parameters of a design."""
        return {label: float(value)
                for (region, part), labels in zip(self.problem.region_slices(), self.labels) if labels
                for label, value in zip(labels, region.map.outline.values(densities[part]))}

    def bounds_reached(self, densities) -> list:
        """Per region {label: 'lower' | 'upper'} of the shape parameters of a design that lie on a bound."""
        found = []
        for (_, part), labels in zip(self.problem.region_slices(), self.labels):
            sides = ['lower' if position <= _ON_BOUND else 'upper' if position >= 1.0 - _ON_BOUND else ''
                     for position in densities[part]] if labels else []
            found.append({label: side for label, side in zip(labels, sides) if side})
        return found

    def run(self, climb) -> np.ndarray:
        """climb(densities, record) -> densities optimises one start (it sets the record's objective_initial and
        stopped). Returns the densities of the best start, which the solvers hold at the end (solved once more unless
        it was the last). A start that fails is left out with a warning; the error of the first is raised when none is
        left, or when there is only one."""
        problem, error, best = self.problem, None, None
        for index, densities in enumerate(self._start_designs()):
            record = {'start': index + 1, 'status': 'completed', 'initial': self._values(densities), 'final': None,
                      'objective_initial': float('nan'), 'objective': float('nan'), 'iterations': 0, 'evaluations': 0,
                      'stopped': '', 'at_bounds': {}}
            self.records.append(record)
            before = problem.n_evaluations
            self._histories.append(problem.begin_start(index))
            try:
                densities = climb(densities, record)
                value = problem.evaluate(densities)[0]   # no solve when current
                record.update(objective=problem.reported(value), final=self._values(densities))
                for reached in self.bounds_reached(densities):
                    record['at_bounds'].update(reached)
                if best is None or value > best[0]:
                    best, self.best = (value, densities), index
            except Cancelled:
                record['status'] = 'cancelled'
                raise
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                if self.count == 1 or isinstance(exc, MemoryRefusedError) or is_out_of_memory(exc):
                    raise
                error = error or exc
                record.update(status='failed', stopped=str(exc))
                problem.last = None   # the solvers may hold part of the design that failed
                self.emit(LogEvent('warning', f'start {index + 1} of {self.count} is left out: {exc}'))
            finally:
                record.update(iterations=problem.iteration, evaluations=problem.n_evaluations - before)
        if best is None:
            raise error
        if self.count > 1:
            self.show(self.best)
            problem.evaluate(best[1])
            self.emit(LogEvent('info', f'best of {self.count} starts: start {self.best + 1}, J = '
                                       f"{self.records[self.best]['objective']:.6g}{problem.unit_text} (all: "
                                       f"{', '.join(_number(record['objective']) for record in self.records)})"))
        return best[1]

    def show(self, index):
        """The regions hold (and their results show) the iterations of this start."""
        self.problem.start = index
        for region, (history, positions) in zip(self.problem.regions, self._histories[index]):
            region.history = history
            if positions is not None:
                region.position_history = positions

    def cancelled(self):
        """After a cancel: the histories of the start whose design the solvers hold, and which start was the best."""
        if self.count == 1 or self.problem.last is None:
            return
        self.show(self.problem.solved_start)
        best = ('' if self.best is None else f'; the best finished one is start {self.best + 1} with J = '
                                             f"{self.records[self.best]['objective']:.6g}{self.problem.unit_text} (its "
                                             'values are in the table of the starts)')
        finished = sum(record['status'] == 'completed' for record in self.records)
        self.emit(LogEvent('warning', f'cancelled with {finished} of {self.count} starts finished: the shape shown is '
                                      f'the last one solved, of start {self.problem.solved_start + 1}{best}'))

    def finish(self, densities, completed) -> dict:
        """Notes and tables of the shape_region results for the finished design, the warning about parameters on a bound
        (a completed run) -> entries of the run summary."""
        entries, told = {}, []
        for index, (region, reached) in enumerate(zip(self.problem.regions, self.bounds_reached(densities))):
            if not region.has_outline:
                continue
            notes = []
            if reached:
                outline = region.map.outline
                limits = {label: (low, high) for label, low, high in zip(self.labels[index], outline.lower,
                                                                         outline.upper)}
                notes.append(', '.join(f"{label} at its {side} bound ({_number(limits[label][side == 'upper'])})"
                                       for label, side in reached.items()))
                told.append(notes[0])
                if completed:
                    notes[0] += ': the best shape may lie beyond; widen the bound if such a shape can be made'
            if self.count > 1:
                notes.append(f'start {self.problem.start + 1} of {self.count}'
                             + (', the best one' if self.problem.start == self.best and completed else ''))
                region.study_extras = self._region_extras(self.labels[index])
            region.study_note = '; '.join(notes)
            entries.setdefault('at_bounds', {}).update(reached)
        if told and completed:
            self.emit(LogEvent('warning', f"the best shape found has {'; '.join(told)}: a better one may lie beyond. "
                                          'Widen the bound if such a shape can be made'))
        if self.count > 1:
            entries.update(best_start=None if self.best is None else self.best + 1, start_seed=self.seed,
                           starts=self.records)
        return entries

    def _region_extras(self, labels) -> dict:
        """The table of the starts as arrays of a shape_region result, NaN where a start did not finish."""
        def rows(key):
            return np.array([[(record[key] or {}).get(label, np.nan) for label in labels] for record in self.records])
        return {'starts_initial': rows('initial'), 'starts_final': rows('final'),
                'starts_objective_initial': np.array([record['objective_initial'] for record in self.records]),
                'starts_objective': np.array([record['objective'] for record in self.records])}


def starts_table(record) -> tuple:
    """(heading, columns, rows) of a run summary's 'optimization' record with several starts, () without: per start the
    values it began and ended with, J, iterations, evaluations and why it stopped. Cells are texts and numbers."""
    starts = (record or {}).get('starts')
    if not starts:
        return ()
    names = list(starts[0]['initial'])
    columns = ['Start', *(f'{name}{when}' for name in names for when in (', start', ', end')), 'J at the start',
               'J at the end', 'Iterations', 'Evaluations', 'Stopped']
    rows = []
    for entry in starts:
        final = entry.get('final') or {}
        rows.append([f"{entry['start']}{' (best)' if entry['start'] == record.get('best_start') else ''}",
                     *(value for name in names for value in (entry['initial'][name], final.get(name))),
                     entry['objective_initial'], entry['objective'], entry['iterations'], entry['evaluations'],
                     {'cancelled': 'cancelled', 'failed': f"left out: {entry['stopped']}"}.get(entry['status'],
                                                                                              entry['stopped'])
                     + (f" ({', '.join(f'{name} on its {side} bound' for name, side in entry['at_bounds'].items())})"
                        if entry['at_bounds'] else '')])
    return f'Starts of the shape search (best: {record.get("best_start") or "none finished"})', columns, rows
