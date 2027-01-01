"""Support forces of a structure at every time step (feature reaction_history of every structural and solid type):
read from the state each step ends in, where the probes are recorded."""
# A support's forces are what its own result table says (extras F_x .., M_x ..), so the two agree by construction.
# Samples at or after a new one's time are dropped first: a step taken back and done again, a second solve at one
# time and a rerun on a kept build leave one sample per time.
import numpy as np

_FORCES = ('F_', 'M_')


class ReactionHistory:
    """times [s] and rows of one solver; sources {support feature: () -> its result table}."""

    def __init__(self, solver):
        self.solver = solver
        self.times, self.rows = [], []
        self.columns, self.units = [], []

    def sample(self, t) -> None:
        solver, t = self.solver, float(t)
        while self.times and self.times[-1] >= t:
            self.times.pop()
            self.rows.pop()
        columns, units, row = [], [], []
        if hasattr(solver, '_probe_values'):   # shell, frame, nonlinear solids: the travel beside the force
            for name, value in solver._probe_values().items():
                columns.append(name)
                units.append(solver._probe_unit(name))
                row.append(float(value))
        for name, read in solver.reaction_sources.items():
            table = read()
            named = dict(zip(table['columns'], table['units']))
            for key, value in table.items():
                if key.startswith(_FORCES):
                    columns.append(f'{name}_{key}')
                    units.append(named[key])
                    row.append(float(value))
        self.columns, self.units = columns, units
        self.times.append(t)
        self.rows.append(np.array(row))

    def table(self) -> dict:
        if not self.times:
            raise ValueError('no support force recorded: run a time_dependent study')
        return {'kind': 'table', 'columns': ['time', *self.columns], 'units': ['s', *self.units],
                'rows': [[t, *row.tolist()] for t, row in zip(self.times, self.rows)], 'ordered': True}


def register_reactions(solver, name, read) -> None:
    """The support feature `name` of the solver, its result table read by read()."""
    if not hasattr(solver, 'reaction_sources'):
        solver.reaction_sources = {}
    solver.reaction_sources[name] = read


def add_reaction_history(solver) -> ReactionHistory:
    if getattr(solver, 'reaction_history', None) is None:
        solver.reaction_history = ReactionHistory(solver)
    return solver.reaction_history


def record_reactions(solver, t) -> None:
    """Called by every _record_probes, after a solve."""
    history = getattr(solver, 'reaction_history', None)
    if history is not None:
        history.sample(t)
