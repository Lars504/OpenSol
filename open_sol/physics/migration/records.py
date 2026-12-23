"""Time records of electromigration: StressProbe (a point), MetalRecord (extremes in bodies, first time a critical
stress is reached) and VoidSurface (a surface held at a stress, from the start or once a critical stress is reached
there, with the void volume). bind() runs once the migrating elements are known; sample() reads the solver's nodal
stress after every solve. Host numpy only."""
import math

import numpy as np

_ON_FACET = 1e-9   # barycentric weight below which a point lies on the facet opposite that corner


def crossing_time(before, after, start, end, level) -> float:
    """Time in [start, end] at which a value going linearly from before (< level) to after (>= level) meets level."""
    return start + (end - start) * (level - before) / (after - before)


class MigrationRecord:
    """Rows of named values per sample; a subclass gives `names` (the first = the result's values), bind, _row."""

    names = ()
    unit = 'Pa'

    def __init__(self, name):
        self.name = name
        self.times, self.rows = [], []

    def bind(self, solver) -> None:
        raise NotImplementedError

    def _row(self, solver) -> tuple:
        raise NotImplementedError

    def sample(self, solver, time) -> None:
        row = self._row(solver)
        if self.times and self.times[-1] == time:   # a fixed-point repeat replaces its sample
            self.rows[-1] = row
            return
        self.times.append(float(time))
        self.rows.append(row)

    def result(self) -> dict:
        columns = np.array(self.rows, dtype=np.float64).reshape(len(self.rows), len(self.names)).T
        return {'kind': 'timeseries', 't': np.array(self.times), 'values': columns[0], 'component': self.names[0],
                'unit': self.unit, **dict(zip(self.names[1:], columns[1:]))}


class StressProbe(MigrationRecord):
    """Stress at a mesh node (triangles) or a located point (tetrahedra)."""

    names = ('stress',)

    def __init__(self, name, node=None, element=None, reference=None):
        super().__init__(name)
        self._node, self._element, self._reference = node, element, reference
        self._nodes = self._weights = None

    def bind(self, solver) -> None:
        if self._node is not None:
            nodes, weights = np.array([self._node]), np.ones(1)
        else:
            reference = np.asarray(self._reference, dtype=np.float64)
            weights = np.concatenate([[1.0 - reference.sum()], reference])
            on = weights > _ON_FACET
            nodes, weights = np.asarray(solver.element_nodes()[self._element])[on], weights[on] / weights[on].sum()
        if not solver.metal_nodes[nodes].all():
            raise ValueError(f"'{self.name}': the point lies in no material with migration constants")
        self._nodes, self._weights = nodes, weights

    def _row(self, solver) -> tuple:
        return (float(solver.system.values[self._nodes] @ self._weights),)


class MetalRecord(MigrationRecord):
    """Largest, mean (per volume) and smallest stress of the masked metal, the place of the largest one, and the time
    and place at which critical_stress is first reached."""

    def __init__(self, name, mask, axes, critical_stress=None):
        super().__init__(name)
        self.names = ('largest', 'mean', 'smallest', *axes)
        self.critical = critical_stress
        self.reached_time = math.inf
        self.reached_at = (math.nan,) * len(axes)
        self._mask = mask
        self._nodes = self._points = self._weights = None

    def bind(self, solver) -> None:
        mask = self._mask & solver.migrates
        if not mask.any():
            raise ValueError(f"'{self.name}': the selection holds no material with migration constants")
        self._nodes = np.unique(solver.element_nodes()[mask])
        self._points = solver.domain.mesh.points[self._nodes]
        weights = solver.system.row_sum_masses(np.ones(mask.size), mask)[self._nodes]
        self._weights = weights / weights.sum()

    def _row(self, solver) -> tuple:
        values = solver.system.values[self._nodes]
        top = int(np.argmax(values))
        return (float(values[top]), float(values @ self._weights), float(values.min()), *self._points[top].tolist())

    def sample(self, solver, time) -> None:
        before = (self.times[-1], self.rows[-1][0]) if self.rows else None
        super().sample(solver, time)
        largest = self.rows[-1][0]
        if not solver.transient:   # one state per solve: judged anew
            self.reached_time = math.inf
            self.reached_at = (math.nan,) * len(self.reached_at)
        if self.critical is None or math.isfinite(self.reached_time) or largest < self.critical:
            return
        self.reached_time = (time if before is None or before[1] >= self.critical
                             else crossing_time(before[1], largest, before[0], time, self.critical))
        self.reached_at = tuple(self.rows[-1][3:])

    def result(self) -> dict:
        result = super().result()
        if self.critical is not None:
            result['reached_time'] = self.reached_time
            result.update({f'reached_{axis}': value for axis, value in zip(self.names[3:], self.reached_at)})
        return result


class VoidSurface(MigrationRecord):
    """Surface held at `stress` (0: a free surface, a void): from the start, or with critical_stress blocked until the
    largest stress on it reaches that value. volume: atoms that went from the surface into the metal, as volume; the
    solver adds it per step. The state the solver changes: is_open, nucleation_time, volume, rate."""

    names = ('void_volume', 'growth_rate', 'largest_stress')

    def __init__(self, name, facets, unit, stress=0.0, critical_stress=None, cross_section=None,
                 resistance_per_length=None):
        super().__init__(name)
        self.unit = unit
        self.selected = np.asarray(facets, dtype=np.int64)
        self.stress, self.critical = float(stress), critical_stress
        self.cross_section, self.resistance_per_length = cross_section, resistance_per_length
        self.facets = self.nodes = self.handle = None
        self.is_open = critical_stress is None
        self.nucleation_time = 0.0 if self.is_open else math.inf
        self.volume = self.rate = 0.0

    def bind(self, solver) -> None:
        """Keep the facets with metal on exactly one side; ValueError without any."""
        pairs = np.asarray(solver.facet_elements(), dtype=np.int64)[self.selected]
        self.facets = self.selected[((pairs >= 0) & solver.migrates[pairs]).sum(axis=1) == 1]
        if not self.facets.size:
            raise ValueError(f"'{self.name}': no surface of a material with migration constants lies at the selection "
                             '(a surface inside the metal is none)')
        self.nodes = np.unique(solver.facet_nodes()[self.facets])

    def largest_stress(self, solver) -> float:
        return float(solver.system.values[self.nodes].max())

    def _row(self, solver) -> tuple:
        return self.volume, self.rate, self.largest_stress(solver)

    def result(self) -> dict:
        result = {**super().result(), 'nucleation_time': self.nucleation_time}
        if self.cross_section is not None:
            result['void_length'] = result['values'] / self.cross_section
            if self.resistance_per_length is not None:
                result['resistance_rise'] = result['void_length'] * self.resistance_per_length
        return result
