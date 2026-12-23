"""A physics seen only on the cells of some materials of another mesh: MaterialFieldView (its state fields moved by a
fem.material_transfer.MaterialTransfer, never mixing materials) and MaterialFieldTerm, the CouplingTerm that reads the
raw source for it. For material laws of a field that jumps at interfaces (an electric field in a Pockels crystal)."""
from collections.abc import Mapping
from types import SimpleNamespace

from ..core.constants import DTYPE
from .coupling_term import CouplingTerm, state_revisions


class MaterialFieldTerm(CouplingTerm):
    """CouplingTerm across meshes whose transform moves the source fields itself (MaterialFieldView.on_cells): the
    builder's transfer, which would interpolate across material interfaces, is not used."""

    def set_mesh_transfers(self, source_transfer=None, value_transfer=None, views=None):
        super().set_mesh_transfers()


class MaterialFieldView:
    """The source physics on the target cells `transfer.cells` as a coupling transform sees it: state() fields and the
    arrays of domain.materials (the target mesh's MaterialGrid) are (k,) arrays. One view serves every term of a
    coupling, so a field moves once per source revision."""

    def __init__(self, transfer, materials, xp):
        self._map = transfer.transfer
        self._cells = xp.asarray(transfer.cells)
        self._shape = materials.shape
        self._xp = xp
        self._solver = None
        self._revision = None
        self._moved = {}   # state name -> (k,) values at _revision
        self.domain = SimpleNamespace(materials=_CellMaterials(materials, self._cells))
        self._materials = materials

    def on_cells(self, transform, source_field, prepare=None):
        """CouplingTerm transform (raw field, source, target) -> full-grid float32 array: transform on the cells of the
        view, 0 elsewhere (None: transform returned None, or the view has no cells). prepare(materials) runs first, on
        the whole MaterialGrid (records a transform must not make on the cells alone)."""
        def on_whole_grid(_field, solver, target=None):
            if not self._cells.size:   # no material with such a law: nothing to inject
                return None
            if prepare is not None:
                prepare(self._materials)
            self._refresh(solver)
            values = transform(self.state()[source_field], self, target)
            if values is None:
                return None
            full = self._xp.zeros(self._shape, dtype=DTYPE)
            full.reshape(-1)[self._cells] = values
            return full
        return on_whole_grid

    def _refresh(self, solver):
        revision = state_revisions({'': solver}, ('',))
        if solver is not self._solver or revision is None or revision != self._revision:
            self._moved.clear()
        self._solver, self._revision = solver, revision

    def state(self):
        return _MovedState(self)

    def moved(self, name):
        """(k,) float32 values of state field `name` on the cells."""
        if name not in self._moved:
            self._moved[name] = self._map.apply(self._solver.state()[name]).astype(DTYPE, copy=False)
        return self._moved[name]


class _MovedState(Mapping):
    """state() mapping of a MaterialFieldView: each field moved on access."""

    def __init__(self, view):
        self._view = view

    def __getitem__(self, name):
        return self._view.moved(name)

    def __contains__(self, name):   # Mapping's own would move the field to find out
        return name in self._view._solver.state()

    def __iter__(self):
        return iter(self._view._solver.state())

    def __len__(self):
        return len(self._view._solver.state())


class _CellMaterials:
    """Read-only MaterialGrid of some cells: arrays gathered on access (sweeps and coupled materials rewrite them),
    property_names and parked as they are."""

    def __init__(self, materials, cells):
        self._materials = materials
        self._cells = cells

    def property_names(self):
        return self._materials.property_names()

    @property
    def parked(self):
        return self._materials.parked

    def __getattr__(self, name):
        if name.startswith('_') or name not in self._materials.property_names():
            raise AttributeError(name)
        return getattr(self._materials, name).reshape(-1)[self._cells]
