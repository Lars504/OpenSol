"""S7.2 grid transfers between the meshes of one build: the transfer factory (tensor <-> tensor: core.grid_transfer;
a triangle mesh: fem.transfer through TriangleTransfer; a tetrahedron mesh: fem.transfer3d through TetrahedronTransfer)
and the rule of where a cross-mesh coupling's transform runs."""
import numpy as np

from ..core.backend import array_module_of
from ..core.constants import DTYPE, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.grid_transfer import GridTransfer


def make_transfer(kind, source_domain, target_domain, axisymmetric=False):
    """GridTransfer ('interpolate' | 'conservative') from source_domain to target_domain (one model window, the
    target's backend); axisymmetric: r-weighted conservative measures. A tetrahedron mesh on either side: a
    TetrahedronTransfer, else a triangle mesh: a TriangleTransfer (same apply interface)."""
    kinds = (source_domain.grid_kind, target_domain.grid_kind)
    if kinds == (TENSOR_MESH, TENSOR_MESH):
        return GridTransfer.between(kind, source_domain, target_domain, axisymmetric)
    if TETRAHEDRON_MESH in kinds:
        return TetrahedronTransfer(kind, source_domain, target_domain, axisymmetric)
    return TriangleTransfer(kind, source_domain, target_domain, axisymmetric)


class _ElementTransfer:
    """GridTransfer interface (apply(array, out=None) -> target-shaped float32) when an element mesh (`element_kind`)
    is involved. An element target is one value per element (P0: materials, source slots); an element source array is
    per element (the field_dofs contract) unless apply gets its dofs (P1 / P2 coefficients); any other length raises.
    One fem FEMTransfer per source space, built on first use (subclasses: _build)."""

    element_kind = None
    tensor_dimensions = 2   # of a tensor grid on the other side (its arrays' ndim)

    def __init__(self, kind, source_domain, target_domain):
        self.kind = kind
        self.source_domain = source_domain
        self.target_domain = target_domain
        # coupling_term: which state arrays move
        self.source_ndim = 1 if source_domain.grid_kind == self.element_kind else self.tensor_dimensions
        self._transfers = {}   # source space key -> (its DofMap or None, FEMTransfer)

    @property
    def nnz(self) -> int:
        return sum(transfer.nnz for _, transfer in self._transfers.values())

    def _p0_dofs(self, mesh):
        raise NotImplementedError

    def _build(self, source_dofs):
        raise NotImplementedError

    def _source_dofs(self, length, dofs):
        """(key, DofMap or None for a tensor source) of a source array of `length` values."""
        if self.source_domain.grid_kind == TENSOR_MESH:
            return TENSOR_MESH, None
        mesh = self.source_domain.mesh
        if dofs is not None:
            if dofs.mesh is not mesh:
                raise ValueError(f"transfer from {self.element_kind} mesh '{self.source_domain.mesh_name}': the dofs "
                                 'belong to another mesh')
            return id(dofs), dofs
        # no dofs: per element by the field_dofs contract (never guessed from the length: a small mesh can have
        # n_elements == n_points)
        if length != mesh.n_elements:
            raise ValueError(f"transfer from {self.element_kind} mesh '{self.source_domain.mesh_name}': {length} "
                             f'values are not one per element ({mesh.n_elements}); pass the dofs of P1 / P2 '
                             'coefficients')
        return 0, self._p0_dofs(mesh)

    def apply(self, array, out=None, dofs=None):
        """Target-shaped float32 transfer of a source array (real; numpy or cupy), into out when given (returned);
        dofs: the fem DofMap of an element source array (None: one value per element)."""
        xp = array_module_of(array)
        if xp.iscomplexobj(array):
            raise ValueError('grid transfer: complex arrays are not transferred (real fields and densities only)')
        key, source_dofs = self._source_dofs(int(np.prod(array.shape)), dofs)
        entry = self._transfers.get(key)
        if entry is None:   # the entry keeps its DofMap alive, so an id(dofs) key is never reused by another one
            entry = self._transfers[key] = (source_dofs, self._build(source_dofs))
        values = entry[1].apply(array if array.dtype == DTYPE else array.astype(DTYPE))
        if out is None:
            return values
        out[...] = values
        return out


class TriangleTransfer(_ElementTransfer):
    """_ElementTransfer between a triangle mesh and a 2D Cartesian tensor grid or another triangle mesh
    (fem.transfer)."""

    element_kind = TRIANGLE_MESH

    def __init__(self, kind, source_domain, target_domain, axisymmetric=False):
        for domain in (source_domain, target_domain):
            if domain.grid_kind not in (TENSOR_MESH, TRIANGLE_MESH):
                raise ValueError(f"no cross-mesh transfers between a {domain.grid_kind} mesh and a triangle mesh "
                                 '(triangle and 2D tensor meshes only)')
            if domain.grid_kind == TENSOR_MESH and (domain.dimensions != 2 or domain.coordinates.polar):
                raise ValueError('transfers with a triangle mesh need a 2D Cartesian tensor grid on the other side')
        super().__init__(kind, source_domain, target_domain)
        self.axisymmetric = bool(axisymmetric) and kind == 'conservative'

    def _p0_dofs(self, mesh):
        from ..fem.dofs import lagrange_dofs
        return lagrange_dofs(mesh, 0)

    def _build(self, source_dofs):
        from ..fem import transfer as fem_transfer
        from ..fem.dofs import lagrange_dofs

        source, target = self.source_domain, self.target_domain
        target_dofs = lagrange_dofs(target.mesh, 0) if target.grid_kind == TRIANGLE_MESH else None
        if source_dofs is None:
            return fem_transfer.tensor_to_triangles(self.kind, *source.cell_edges(), source.physical_window(),
                                                    target_dofs, self.axisymmetric)
        if target_dofs is None:
            return fem_transfer.triangles_to_tensor(self.kind, source_dofs, *target.cell_edges(),
                                                    target.physical_window(), self.axisymmetric)
        return fem_transfer.triangles_to_triangles(self.kind, source_dofs, target_dofs, self.axisymmetric)


class TetrahedronTransfer(_ElementTransfer):
    """_ElementTransfer between a tetrahedron mesh and a 3D Cartesian tensor grid or another tetrahedron mesh
    (fem.transfer3d: sampled overlaps, the domains' kept point locators). No axisymmetric measure (3D)."""

    element_kind = TETRAHEDRON_MESH
    tensor_dimensions = 3

    def __init__(self, kind, source_domain, target_domain, axisymmetric=False):
        if axisymmetric:
            raise ValueError('transfers with a tetrahedron mesh are 3D: no axisymmetric (r-weighted) measure')
        for domain in (source_domain, target_domain):
            if domain.grid_kind == TETRAHEDRON_MESH:
                continue
            if domain.grid_kind != TENSOR_MESH or domain.dimensions != 3:
                raise ValueError(f'no cross-mesh transfers between a {domain.dimensions}D {domain.grid_kind} mesh and '
                                 'a tetrahedron mesh (a 3D tensor grid or another tetrahedron mesh only)')
            if domain.coordinates.polar:
                raise ValueError('transfers with a tetrahedron mesh need a Cartesian 3D tensor grid on the other side, '
                                 'not a cylindrical (r, phi, z) sector')
        super().__init__(kind, source_domain, target_domain)

    def _p0_dofs(self, mesh):
        from ..fem.dofs3d import lagrange_dofs_3d
        return lagrange_dofs_3d(mesh, 0)

    def _build(self, source_dofs):
        from ..fem import transfer3d

        source, target = self.source_domain, self.target_domain
        target_dofs = self._p0_dofs(target.mesh) if target.grid_kind == TETRAHEDRON_MESH else None
        if source_dofs is None:
            return transfer3d.tensor_to_tetrahedra(self.kind, *source.cell_edges(), source.physical_window(),
                                                   target_dofs, target.point_locator())
        if target_dofs is None:
            return transfer3d.tetrahedra_to_tensor(self.kind, source_dofs, *target.cell_edges(),
                                                   target.physical_window(), source.point_locator())
        return transfer3d.tetrahedra_to_tetrahedra(self.kind, source_dofs, target_dofs, source.point_locator(),
                                                   target.point_locator())


def transform_side(coupling_type) -> str:
    """'target' when a cross-mesh coupling's transform runs on the target mesh (mesh_transfer 'field'), 'source' for
    'value'; ValueError for a one-mesh type (None)."""
    if coupling_type.mesh_transfer == 'field':
        return 'target'
    if coupling_type.mesh_transfer == 'value':
        return 'source'
    raise ValueError(f"coupling type '{coupling_type.name}' works within one mesh only (mesh_transfer None)")


def transfer_kind(coupling_type) -> str:
    """GridTransfer kind of a cross-mesh coupling: 'interpolate' for 'field', the type's value_kind for 'value'."""
    return 'interpolate' if transform_side(coupling_type) == 'target' else coupling_type.value_kind
