"""Where a nonlinear.StateTerm reads T and writes its linearised loss: cells of a tensor mesh (CellSite, FaceSite with
the half cell between centre and face, PatchSite, SectionSite) and edges / faces / elements of an element mesh
(EntitySite, ElementSite; FacetSite: both sides of a contact layer). write() replaces what the site wrote before;
clear() takes it away."""
import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...fem.diffusion import EdgeCondition, element_means


# ---- tensor meshes (HeatPhysics) ----
class CellSite:
    """Flat unique window cells with a surface `area` each [m^2; planar 2D: per m; axisymmetric: whole ring], T of the
    cell."""

    def __init__(self, heat, cells, area):
        self.heat, self.cells, self.area = heat, cells, area
        zeros = heat.xp.zeros(cells.shape, dtype=heat.system.dtype)
        self._applied = zeros, zeros

    def temperature(self):
        return self.heat._current_rise().reshape(-1)[self.cells].astype(np.float64) + self.heat.T0

    def write(self, point, slope, loss) -> None:
        self._apply(self.area * slope, self.area * (slope * (point - self.heat.T0) - loss))

    def clear(self) -> None:
        zeros = self.heat.xp.zeros(self.cells.shape)
        self._apply(zeros, zeros)

    def _apply(self, conductance, drive) -> None:
        system = self.heat.system
        conductance, drive = conductance.astype(system.dtype), drive.astype(system.dtype)
        old_conductance, old_drive = self._applied
        system.add_cell_loss(self.cells, conductance - old_conductance, drive - old_drive)
        self._applied = conductance, drive


class FaceSite(CellSite):
    """The boundary cells of an outer face with T on the face itself: the loss passes the half cell between the centre
    and the face, as the Robin condition of a fixed h does."""

    def __init__(self, heat, cells, area, half_width, conductivity):
        super().__init__(heat, cells, area)
        self._half_width, self._conductivity = half_width, conductivity   # conductivity() -> k per cell now
        self._law = None

    def _half_cell(self):
        return self._conductivity().astype(np.float64) / self._half_width

    def temperature(self):
        centre = super().temperature()
        if self._law is None:
            return centre
        point, slope, loss = self._law
        half = self._half_cell()
        return self.heat.xp.where(half > 0.0, point + (half * (centre - point) - loss) / (half + slope), centre)

    def write(self, point, slope, loss) -> None:
        half = self._half_cell()
        share = half / (half + slope)
        super().write(point, share * slope, share * loss)
        self._law = point, slope, loss


class PatchSite:
    """Patches of a surface-to-surface enclosure (host arrays), several per owner cell."""

    def __init__(self, heat, owners, areas):
        cells, self._inverse = np.unique(owners, return_inverse=True)
        self._areas = areas
        self._cells = CellSite(heat, heat.xp.asarray(cells), 1.0)
        self.heat = heat

    def _sum(self, values):
        return self.heat.xp.asarray(np.bincount(self._inverse, self._areas * values,
                                                minlength=int(self._cells.cells.size)))

    def temperature(self) -> np.ndarray:
        return np.asarray(to_host(self._cells.temperature()), dtype=np.float64)[self._inverse]

    def write(self, point, slope, loss) -> None:
        self._cells._apply(self._sum(slope), self._sum(slope * (point - self.heat.T0) - loss))

    def clear(self) -> None:
        self._cells.clear()

    def add_inflow(self, flux, load) -> None:
        load[self._cells.cells] += self._sum(flux)


class SectionSite(CellSite):
    """The cells a current flows through; area = cell areas, write() takes a loss per volume."""

    def __init__(self, heat, cells):
        super().__init__(heat, cells, heat.system.cell_area.reshape(-1)[cells].astype(np.float64))
        self._heat = None

    def write_heat(self, density) -> None:
        """Heat [W/m^3] per cell in Q_ext, in place of the last one."""
        density = density.astype(DTYPE)
        applied = self.heat._applied_source_window
        flat = self.heat.xp.unravel_index(self.cells, applied.shape)   # a view of the full grid: not contiguous
        applied[flat] += density if self._heat is None else density - self._heat
        self._heat = density

    def add_inflow(self, density, load) -> None:
        load[self.cells] += self.area * density


# ---- element meshes (FEMHeatMixin) ----
class EntitySite:
    """Mesh edges (triangles) / faces (tetrahedra): a Robin condition with its own h and external temperature each, T
    at their middle."""

    def __init__(self, heat, entities):
        self.heat, self.entities = heat, entities
        self._handle = heat._add_entity_condition(entities, EdgeCondition('robin'))

    @property
    def area(self) -> np.ndarray:
        return self.heat._entity_weights(self.entities)[1].sum(axis=1)

    def temperature(self) -> np.ndarray:
        return self.heat.T0 + self.heat._entity_rise(self.entities)

    def write(self, point, slope, loss) -> None:
        h, external = np.zeros((2, self.heat._entity_count()))
        losing = slope > 0.0
        h[self.entities] = slope
        external[self.entities] = np.where(losing, point - loss / np.where(losing, slope, 1.0) - self.heat.T0, 0.0)
        self._set(h, external)

    def clear(self) -> None:
        self._set(0.0, 0.0)

    def _set(self, h, external) -> None:
        self.heat._set_entity_condition(self._handle, EdgeCondition('robin', h=h, external=external))
        self.heat._rhs_changed()

    def add_inflow(self, flux, load) -> None:
        ids, weights = self.heat._entity_weights(self.entities)
        load.nodal += np.bincount(ids.ravel(), (weights * flux[:, None]).ravel(), minlength=load.nodal.size)


class ElementSite:
    """Elements a current flows through: mean T, a loss per volume."""

    def __init__(self, heat, elements):
        self.heat, self.elements = heat, elements
        self.area = heat.domain.element_areas()[elements]
        self._loss = 0.0, 0.0
        self._heat = None

    def temperature(self) -> np.ndarray:
        if self.heat.system.dofs is None:   # before the first assembly
            return np.asarray(to_host(self.heat.T), dtype=np.float64)[self.elements]
        return self.heat.T0 + element_means(self.heat.system.element_integrals())[0][self.elements]

    def write(self, point, slope, loss) -> None:
        system = self.heat.system
        drive = slope * (point - self.heat.T0) - loss
        if np.array_equal(slope, self._loss[0]) and np.array_equal(drive, self._loss[1]):
            return   # a resistivity without temperature: the operator stays
        system.loss_coefficient[self.elements] += slope - self._loss[0]
        system.loss_drive[self.elements] += drive - self._loss[1]
        system.loss_coefficient[self.elements] = np.maximum(system.loss_coefficient[self.elements], 0.0)
        self._loss = slope, drive
        system.operator_dirty = True
        self.heat._rhs_changed()

    def write_heat(self, density) -> None:
        heat = self.heat
        density = density.astype(DTYPE)
        heat.Q_ext[heat.xp.asarray(self.elements)] += heat.xp.asarray(
            density if self._heat is None else density - self._heat)
        self._heat = density

    def add_inflow(self, density, load) -> None:
        load.elements[self.elements] += density


class FacetSite:
    """The facets of a contact layer of an element mesh, for a contact_layers.ContactTerm."""

    def __init__(self, heat, layer):
        self.heat, self.layer = heat, layer

    def sides(self) -> tuple:
        return self.heat._facet_sides(self.layer)

    def write(self, h) -> None:
        self.layer['inflow'] = None
        if not np.array_equal(h, self.layer['facet_h']):
            self.heat._set_facet_conductance(self.layer, h)

    def add_inflow(self, flux, load) -> None:
        self.layer['inflow'] = flux
        inner, outer, unit, _ = self.heat._layer_traces(self.layer)
        heat, count = (unit * flux[:, None]).ravel(), load.nodal.size
        load.nodal += np.bincount(outer.ravel(), heat, minlength=count)
        load.nodal -= np.bincount(inner.ravel(), heat, minlength=count)


class ElementLoad:
    """Heat beside the sources of an element mesh: nodal [W; per m] in the full numbering, elements [W/m^3]."""

    def __init__(self, n_dofs, n_elements):
        self.nodal, self.elements = np.zeros(n_dofs), np.zeros(n_elements)
