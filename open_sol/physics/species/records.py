"""Time records of species_transport: SpeciesRecord (named columns, one row per sample), a point, the amount in bodies
and the amounts per time that pass a boundary feature. Host numpy; the solver samples them after every solve."""
import numpy as np

from .renderer import CONCENTRATION_UNIT, CONCENTRATIONS

AMOUNT, MEAN_CONCENTRATION = 'amount', 'mean_concentration'


class SpeciesRecord:
    """names[0] is the result's 'values' (in `unit`), the other columns are extra keys. A row None (no value yet, e.g.
    a flow before the first step) takes no sample."""

    names = ()
    unit = CONCENTRATION_UNIT

    def __init__(self, name):
        self.name = name
        self.times, self.rows = [], []

    def bind(self, solver) -> None:
        """Called once at the end of the solver's finalize."""

    def row(self, solver):
        raise NotImplementedError

    def sample(self, solver, time) -> None:
        row = self.row(solver)
        if row is None:
            return
        if self.times and self.times[-1] == time:   # a repeated solve at one time replaces its sample
            self.rows[-1] = row
            return
        self.times.append(float(time))
        self.rows.append(tuple(row))

    def result(self) -> dict:
        columns = np.array(self.rows, dtype=np.float64).reshape(len(self.rows), len(self.names)).T
        return {'kind': 'timeseries', 't': np.array(self.times), 'values': columns[0], 'component': self.names[0],
                'unit': self.unit, **dict(zip(self.names[1:], columns[1:]))}


class PointRecord(SpeciesRecord):
    """Concentration at a mesh node."""

    def __init__(self, name, species, node):
        super().__init__(name)
        self.species, self.node = species, int(node)
        self.names = (CONCENTRATIONS[species],)

    def bind(self, solver) -> None:
        if solver.ids[self.species, self.node] < 0:
            raise ValueError(f"{solver.label}: the point of '{self.name}' lies where species {self.species + 1} cannot "
                             'go')

    def row(self, solver) -> tuple:
        return (solver.concentration(self.species)[self.node],)


class AmountRecord(SpeciesRecord):
    """Dissolved amount of a species in bodies [mol; planar mol/m], or its mean concentration there."""

    def __init__(self, name, species, mask, quantity, whole):
        super().__init__(name)
        self.species, self.mask, self.quantity = species, mask, quantity
        self.names = (quantity,)
        if quantity == AMOUNT:
            self.unit = 'mol' if whole else 'mol/m'
        self._volumes = None

    def bind(self, solver) -> None:
        self._volumes = solver.domains[self.species].box_volumes(self.mask)
        if not self._volumes.any():
            raise ValueError(f"{solver.label}: '{self.name}' selects no material in which species {self.species + 1} "
                             'can go')

    def row(self, solver) -> tuple:
        amount = float(self._volumes @ solver.concentration(self.species))
        return (amount * solver.volume_factor if self.quantity == AMOUNT else amount / float(self._volumes.sum()),)


class InflowRecord(SpeciesRecord):
    """Amount per time entering the solution through a boundary feature (< 0: leaving), species by species."""

    def __init__(self, name, species, whole):
        """species: indices, the first one is the 'values' column."""
        super().__init__(name)
        self.names = tuple(f'inflow_{index + 1}' for index in species)
        self.species = tuple(species)
        self.unit = 'mol/s' if whole else 'mol/(m s)'

    def row(self, solver):
        inflow = solver.inflows.get(self.name)
        return None if inflow is None else tuple(inflow.get(index, 0.0) for index in self.species)
