"""Time records of moisture_transport: MoistureRecord (one sample per time step) and its kinds PointRecord,
SurfaceRecord and ContentRecord. bind() runs once the absorbing elements are known; sample() reads the solver's nodal p
and the laws of the current temperature. Host numpy only."""
import numpy as np

from .renderer import CONCENTRATION, HUMIDITY, RECORDED, VAPOUR_PRESSURE

MASS, MEAN_CONCENTRATION = 'mass', 'mean_concentration'
CONTENT_QUANTITIES = (MASS, MEAN_CONCENTRATION)
_ON_FACET = 1e-9   # barycentric weight below which a point lies on the facet opposite that corner


class MoistureRecord:
    """Rows (t [s], value) of one quantity plus named extra columns; a subclass gives bind and _values."""

    def __init__(self, name, quantity, unit):
        self.name, self.quantity, self.unit = name, quantity, unit
        self.times, self.rows = [], []

    def bind(self, solver) -> None:
        raise NotImplementedError

    def _values(self, solver) -> tuple:
        """(value, *extras) now."""
        raise NotImplementedError

    def sample(self, solver, time) -> None:
        values = self._values(solver)
        if self.times and self.times[-1] == time:   # a fixed-point repeat replaces its sample
            self.rows[-1] = values
            return
        self.times.append(float(time))
        self.rows.append(values)

    def columns(self) -> np.ndarray:
        """Float64 (number of values per row, n)."""
        return np.array(self.rows, dtype=np.float64).reshape(len(self.rows), -1).T

    def result(self) -> dict:
        columns = self.columns()
        return {'kind': 'timeseries', 't': np.array(self.times),
                'values': columns[0] if len(self.rows) else np.zeros(0), 'component': self.quantity,
                'unit': self.unit}


def _law_values(solver, elements, pressure, quantity):
    """p, p / p_sat(T) or S(T) p on the side of `elements` (same shape as pressure)."""
    if quantity == VAPOUR_PRESSURE:
        return pressure
    if quantity == HUMIDITY:
        return pressure / np.broadcast_to(solver.saturation, solver.absorbing.shape)[elements]
    return pressure * solver.solubility[elements]


class PointRecord(MoistureRecord):
    """p, humidity or concentration at a point: a mesh node (triangles) or a located point (tetrahedra). Humidity and
    concentration take the law of the absorbing elements that hold the point (their mean, when T differs there)."""

    def __init__(self, name, quantity, node=None, element=None, reference=None):
        super().__init__(name, quantity, RECORDED[quantity])
        self._node, self._element, self._reference = node, element, reference
        self._nodes = self._weights = self._elements = None

    def bind(self, solver) -> None:
        """ValueError off the absorbing materials, or for a concentration where materials of different solubility meet
        (it jumps there)."""
        element_nodes = solver.element_nodes()
        if self._node is not None:
            nodes, weights = np.array([self._node]), np.ones(1)
        else:
            reference = np.asarray(self._reference, dtype=np.float64)
            weights = np.concatenate([[1.0 - reference.sum()], reference])
            on = weights > _ON_FACET
            nodes, weights = np.asarray(element_nodes[self._element])[on], weights[on] / weights[on].sum()
        around = np.ones(len(element_nodes), dtype=bool)
        for node in nodes:
            around &= (element_nodes == node).any(axis=1)
        self._elements = np.flatnonzero(around & solver.absorbing)
        if not self._elements.size:
            raise ValueError(f"'{self.name}': the point lies in no material that takes up water")
        if self.quantity == CONCENTRATION and not solver.same_solubility(self._elements):
            raise ValueError(f"'{self.name}': the point lies where materials of different solubility meet; the "
                             'concentration jumps there: move the point into one material, or record vapour_pressure '
                             'or relative_humidity')
        self._nodes, self._weights = nodes, weights

    def _values(self, solver) -> tuple:
        pressure = float(solver.system.values[self._nodes] @ self._weights)
        return (float(np.mean(_law_values(solver, self._elements, pressure, self.quantity))),)


class SurfaceRecord(MoistureRecord):
    """Mean (area weighted) and largest value over boundary facets; concentration and humidity on the side of the
    selected bodies, on the other side where that one takes up no water."""

    def __init__(self, name, quantity, facets, body=None):
        super().__init__(name, quantity, RECORDED[quantity])
        self._facets, self._body = np.asarray(facets, dtype=np.int64), body
        self._dofs = self._weights = self._elements = None

    def bind(self, solver) -> None:
        pairs = np.asarray(solver.facet_elements(), dtype=np.int64)[self._facets]
        absorbs = (pairs >= 0) & solver.absorbing[pairs]
        preferred = absorbs if self._body is None else absorbs & self._body[pairs]
        side = np.argmax(np.where(preferred.any(axis=1)[:, None], preferred, absorbs), axis=1)
        found = absorbs.any(axis=1)
        if not found.any():
            raise ValueError(f"'{self.name}': no material that takes up water lies at the selected surface")
        self._elements = pairs[np.arange(len(pairs)), side][found]
        self._dofs, self._weights = solver.facet_trace(self._facets[found])

    def _values(self, solver) -> tuple:
        values = _law_values(solver, self._elements[:, None], solver.system.values[self._dofs], self.quantity)
        return float((self._weights * values).sum() / self._weights.sum()), float(values.max())

    def result(self) -> dict:
        columns = self.columns()
        return {**super().result(), 'largest': columns[1] if len(self.rows) else np.zeros(0)}


class ContentRecord(MoistureRecord):
    """Dissolved water of the masked elements: mass [kg; planar kg/m] or mass per volume of the absorbing part."""

    def __init__(self, name, quantity, mask, three_d_mass):
        if quantity not in CONTENT_QUANTITIES:
            raise ValueError(f"quantity must be one of {', '.join(CONTENT_QUANTITIES)}, got {quantity!r}")
        super().__init__(name, quantity, 'kg/m^3' if quantity == MEAN_CONCENTRATION else
                         'kg' if three_d_mass else 'kg/m')
        self._mask = mask
        self._volume = self._masses = self._masses_of = None

    def bind(self, solver) -> None:
        self._mask = self._mask & solver.absorbing
        if not self._mask.any():
            raise ValueError(f"'{self.name}': the selection holds no material that takes up water")
        self._volume = float(solver.system.row_sum_masses(np.ones(self._mask.size), self._mask).sum())

    def _values(self, solver) -> tuple:
        if self._masses_of is not solver.solubility:   # replaced with every new temperature
            self._masses_of = solver.solubility
            self._masses = solver.system.row_sum_masses(solver.solubility, self._mask)
        content = float(self._masses @ solver.system.values)
        return (content / self._volume if self.quantity == MEAN_CONCENTRATION else content * solver.volume_factor,)

    def result(self) -> dict:
        """The series plus 'uptake': the change since its first sample (what a weighing shows)."""
        result = super().result()
        values = result['values']
        return {**result, 'uptake': values - values[0] if values.size else values}
