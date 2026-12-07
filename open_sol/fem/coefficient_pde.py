"""Coefficient-form PDE building blocks on triangle and tetrahedron meshes (physics-neutral; physics/pde owns the
coefficients): CoefficientSpace = Lagrange P1 / P2 space of N interleaved fields (dof N d + k) on the active elements,
its element chunks with cached quadrature geometry, field interpolation at the quadrature points, the residual vector
and the Jacobian blocks of the generic weak form

    R_k,i = sum_q w [F_k . grad phi_i + S_k phi_i]   (minus boundary terms the caller adds)

from per-point F_k (d-vector), S_k and their derivatives with respect to every field value u_l and gradient grad u_l,
summed on one FixedPatternCsr (block N, constant pattern: factor plans reused); boundary traces (edges / faces) for
flux terms and dof points for Dirichlet values. DeformedMesh: a mesh view with moved nodes (ALE): every geometry here
reads `points` / `midside_points` of the mesh it is given, so a moved view re-assembles on the deformed elements.
Host numpy."""
# Rules: degree 2 order + 2 on triangles (Dunavant 4 / 6; isoparametric P2 elements on curved edges take the same
# rule), 2 order + 1 on tetrahedra (straight elements: TetrahedronMesh.edge_midpoints is ignored, so curved P2
# tetrahedra are subparametric here); edges Gauss 2 order + 2, faces Dunavant 2 order + 2.
# Chunks of CHUNK_ELEMENTS active elements bound the (m, q, n, d) temporaries; the geometry of every chunk is kept while
# the mesh view is unchanged and the kept bytes stay under GEOMETRY_CACHE_BYTES (else recomputed per assembly).
from dataclasses import dataclass

import numpy as np

from .dofs import lagrange_dofs
from .dofs3d import lagrange_dofs_3d
from .elements import edge_geometry, element_geometry, lagrange_basis, physical_gradients
from .elements3d import lagrange_basis_3d, piola_vectors_3d, tetrahedron_geometry
from .fixed_pattern import FixedPatternCsr
from .quadrature import gauss_line, triangle_rule
from .quadrature3d import tetrahedron_rule, triangle_face_rule

CHUNK_ELEMENTS = 8192
GEOMETRY_CACHE_BYTES = 256 * 2 ** 20


class DeformedMesh:
    """View of a TriangleMesh / TetrahedronMesh whose nodes moved by `displacement` (n_points, d) [m]: `points` and
    (triangles) `midside_points` replaced (a midside point moves by the mean of its end nodes' displacement, so a
    curved edge keeps its bulge), every other attribute read from the base mesh."""

    def __init__(self, mesh, displacement):
        displacement = np.asarray(displacement, dtype=np.float64)
        if displacement.shape != mesh.points.shape:
            raise ValueError(f'DeformedMesh: displacement shape {displacement.shape}, expected {mesh.points.shape}')
        self.base = mesh
        self.points = mesh.points + displacement
        if hasattr(mesh, 'midside_points'):
            edges = mesh.edges
            self.midside_points = mesh.midside_points + 0.5 * (displacement[edges[:, 0]] + displacement[edges[:, 1]])

    def __getattr__(self, name):
        return getattr(self.base, name)


def is_tetrahedral(mesh) -> bool:
    """True for a TetrahedronMesh (or a view of one), False for a TriangleMesh."""
    return hasattr(mesh, 'tets')


@dataclass(frozen=True, eq=False)
class ChunkGeometry:
    """Quadrature data of one element chunk: physical points (m, q, d), weights w det J (m, q), basis gradients
    (m, q, n, d); the basis values (q, n) are the space's."""
    points: np.ndarray
    weights: np.ndarray
    gradients: np.ndarray

    @property
    def nbytes(self) -> int:
        return int(self.points.nbytes + self.weights.nbytes + self.gradients.nbytes)


class CoefficientSpace:
    """Lagrange P1 / P2 space of n_fields interleaved fields on the `active` elements (bool per element) of a
    TriangleMesh (2D) or TetrahedronMesh (3D); dofs numbered on the full mesh (full: DofMap / DofMap3D), the dofs of
    no active element are inactive (fixed by the caller). Global unknown of field k at dof d: n_fields d + k."""

    def __init__(self, mesh, order, active, n_fields):
        if order not in (1, 2):
            raise ValueError(f'CoefficientSpace: element order must be 1 or 2, got {order!r}')
        self.mesh = mesh
        self.order = int(order)
        self.n_fields = int(n_fields)
        self.tetrahedral = is_tetrahedral(mesh)
        self.dimension = 3 if self.tetrahedral else 2
        active = np.asarray(active, dtype=bool)
        if active.shape != (mesh.n_elements,):
            raise ValueError(f'CoefficientSpace: active mask of shape {active.shape}, expected ({mesh.n_elements},)')
        if not active.any():
            raise ValueError('CoefficientSpace: no active element')
        self.active = active
        self.elements = np.flatnonzero(active).astype(np.int64)
        if self.tetrahedral:
            self.full = lagrange_dofs_3d(mesh, self.order)
            self.element_map = lagrange_dofs_3d(mesh, 0)
            rule = tetrahedron_rule(2 * self.order + 1)
            self.basis_values, self.reference_gradients = lagrange_basis_3d(self.order, rule.points)
            self.geometry_order = 1
        else:
            self.geometry_order = 1 if self.order == 1 else 2
            self.full = lagrange_dofs(mesh, self.order, geometry_order=self.geometry_order)
            self.element_map = lagrange_dofs(mesh, 0, geometry_order=self.geometry_order)
            rule = triangle_rule(min(2 * self.order + 2, 6))
            self.basis_values, self.reference_gradients = lagrange_basis(self.order, rule.points)
        self.reference_points = rule.points
        self.rule_weights = rule.weights
        self.n_points = len(rule.weights)
        self.n_dofs = int(self.full.n_dofs)
        self.n_unknowns = self.n_fields * self.n_dofs
        self.element_dofs = np.ascontiguousarray(self.full.element_dofs[self.elements], dtype=np.int64)
        self.n_local = self.element_dofs.shape[1]
        self.active_dofs = np.zeros(self.n_dofs, dtype=bool)
        self.active_dofs[self.element_dofs.ravel()] = True
        self.chunks = [np.arange(start, min(start + CHUNK_ELEMENTS, len(self.elements)))
                       for start in range(0, len(self.elements), CHUNK_ELEMENTS)]
        self.pattern = None
        self._geometry_mesh = None   # mesh view the kept geometry belongs to
        self._geometry = {}

    # ---- unknown numbering ----
    def unknowns(self, dofs, field) -> np.ndarray:
        """Int64 global unknowns of field `field` at dofs."""
        return self.n_fields * np.asarray(dofs, dtype=np.int64) + int(field)

    def build_pattern(self, free) -> None:
        """FixedPatternCsr of the element blocks (block n_fields, one group per chunk) restricted to `free` (bool per
        unknown); built once per free set."""
        free = np.asarray(free, dtype=bool)
        if free.shape != (self.n_unknowns,):
            raise ValueError(f'CoefficientSpace: free mask of shape {free.shape}, expected ({self.n_unknowns},)')
        self.pattern = FixedPatternCsr(self.n_unknowns, [self.element_dofs[chunk] for chunk in self.chunks],
                                       free=free, block=self.n_fields)

    # ---- geometry ----
    def geometry(self, mesh, index) -> ChunkGeometry:
        """ChunkGeometry of chunk `index` on mesh view `mesh` (the base mesh or a DeformedMesh of it); kept while the
        same view object is asked (a new deformation is a new view)."""
        if mesh is not self._geometry_mesh:
            self._geometry = {}
            self._geometry_mesh = mesh
        found = self._geometry.get(index)
        if found is not None:
            return found
        elements = self.elements[self.chunks[index]]
        if self.tetrahedral:
            geometry = tetrahedron_geometry(mesh, elements)
            points = geometry.points(self.reference_points)
            gradients = piola_vectors_3d(self.reference_gradients, geometry)
            weights = np.abs(geometry.determinant)[:, None] * self.rule_weights[None, :]
        else:
            geometry = element_geometry(mesh, elements, self.reference_points, self.geometry_order)
            points = geometry.points
            gradients = physical_gradients(self.reference_gradients, geometry.inverse)
            weights = geometry.determinant * self.rule_weights[None, :]
        found = ChunkGeometry(points, weights, gradients)
        if sum(item.nbytes for item in self._geometry.values()) + found.nbytes <= GEOMETRY_CACHE_BYTES:
            self._geometry[index] = found
        return found

    def element_measures(self, mesh) -> np.ndarray:
        """Area / volume (float64 (n_active,)) of every active element on mesh view `mesh`."""
        measures = np.empty(len(self.elements))
        for index, chunk in enumerate(self.chunks):
            measures[chunk] = self.geometry(mesh, index).weights.sum(axis=1)
        return measures

    def dof_points(self, mesh) -> np.ndarray:
        """Float64 (n_dofs, d) interpolation points on mesh view `mesh`: nodes, then (P2) the edge nodes (triangles:
        mesh midside points, tetrahedra: chord midpoints)."""
        ids = self.full.global_ids if not self.tetrahedral else np.arange(self.n_dofs)
        points = np.empty((self.n_dofs, self.dimension))
        is_node = ids < mesh.n_points
        points[is_node] = mesh.points[ids[is_node]]
        edges = ids[~is_node] - mesh.n_points
        if len(edges):
            if self.tetrahedral:
                points[~is_node] = mesh.points[mesh.edges[edges]].mean(axis=1)
            else:
                points[~is_node] = mesh.midside_points[edges]
        return points

    # ---- fields at the quadrature points ----
    def interpolate(self, mesh, index, vector) -> tuple:
        """(values (m, q, N), gradients (m, q, N, d)) of the interleaved vector (n_unknowns,) on chunk `index`."""
        geometry = self.geometry(mesh, index)
        local = vector.reshape(self.n_dofs, self.n_fields)[self.element_dofs[self.chunks[index]]]   # (m, n, N)
        values = np.einsum('qn,mnk->mqk', self.basis_values, local)
        gradients = np.einsum('mqna,mnk->mqka', geometry.gradients, local)
        return values, gradients

    def interpolate_values(self, mesh, index, vector) -> np.ndarray:
        """Values (m, q, N) only (time derivatives, mass terms)."""
        local = vector.reshape(self.n_dofs, self.n_fields)[self.element_dofs[self.chunks[index]]]
        return np.einsum('qn,mnk->mqk', self.basis_values, local)

    # ---- residual and Jacobian ----
    def residual_blocks(self, mesh, index, flux, source) -> np.ndarray:
        """Local residuals (m, n N) (row N i + k) of sum_q w [F_k . grad phi_i + S_k phi_i]; flux (m, q, N, d),
        source (m, q, N)."""
        geometry = self.geometry(mesh, index)
        weights = geometry.weights
        local = np.einsum('mqia,mqka->mik', geometry.gradients, flux * weights[:, :, None, None])
        local += np.einsum('qi,mqk->mik', self.basis_values, source * weights[:, :, None])
        return local.reshape(len(weights), -1)

    def jacobian_blocks(self, mesh, index, dflux_dvalue, dflux_dgradient, dsource_dvalue, dsource_dgradient):
        """Element blocks (m, n N, n N) (row N i + k, column N j + l) of the derivatives of the chunk residuals:
        dflux_dvalue (m, q, N, N, d) = dF_k / du_l, dflux_dgradient (m, q, N, N, d, d) = dF_k,a / d(du_l / dx_b),
        dsource_dvalue (m, q, N, N), dsource_dgradient (m, q, N, N, d); None = zero."""
        geometry = self.geometry(mesh, index)
        weights = geometry.weights
        gradients = geometry.gradients
        values = self.basis_values
        m, n, count = len(weights), self.n_local, self.n_fields
        blocks = np.zeros((m, n, count, n, count))
        if dflux_dgradient is not None:
            weighted = gradients * weights[:, :, None, None]
            inner = np.einsum('mqklab,mqjb->mqklaj', dflux_dgradient, gradients)
            blocks += np.einsum('mqia,mqklaj->mikjl', weighted, inner)
        if dflux_dvalue is not None:
            weighted = gradients * weights[:, :, None, None]
            blocks += np.einsum('mqia,mqkla,qj->mikjl', weighted, dflux_dvalue, values, optimize=True)
        if dsource_dgradient is not None:
            weighted = dsource_dgradient * weights[:, :, None, None, None]
            blocks += np.einsum('qi,mqklb,mqjb->mikjl', values, weighted, gradients, optimize=True)
        if dsource_dvalue is not None:
            weighted = dsource_dvalue * weights[:, :, None, None]
            blocks += np.einsum('qi,mqkl,qj->mikjl', values, weighted, values, optimize=True)
        return blocks.reshape(m, n * count, n * count)

    def scatter_vector(self, target, index, local) -> None:
        """target (n_unknowns,) += local residuals (m, n N) of chunk `index`."""
        dofs = self.element_dofs[self.chunks[index]]
        unknowns = (self.n_fields * dofs[:, :, None] + np.arange(self.n_fields)).reshape(len(dofs), -1)
        target += np.bincount(unknowns.ravel(), weights=local.ravel(), minlength=self.n_unknowns)

    def add_jacobian(self, data, index, blocks) -> None:
        """Pattern data += the element blocks of chunk `index` (build_pattern first)."""
        self.pattern.add(data, index, blocks)


class BoundaryTrace:
    """Quadrature on boundary entities of a CoefficientSpace (triangles: mesh edges, tetrahedra: mesh faces): the
    entity dofs (k, r) in the trace basis order, the trace basis values (q, r) and per mesh view the points (k, q, d),
    weights (k, q) and (triangles) unit normals turned -90 deg from the edge tangent (lower -> higher node)."""

    def __init__(self, space, entities):
        self.space = space
        self.entities = np.unique(np.asarray(entities, dtype=np.int64))
        order = space.order
        if space.tetrahedral:
            self.local_ids = space.full.face_local_dofs(self.entities)   # global ids = dofs on the full 3D map
            bary, self.rule_weights = triangle_face_rule(2 * order + 2)
            self.bary = bary
            if order == 1:
                self.values = np.array(bary)
            else:
                a, b, c = bary[:, 0], bary[:, 1], bary[:, 2]
                self.values = np.column_stack([a * (2 * a - 1), b * (2 * b - 1), c * (2 * c - 1),
                                               4 * a * b, 4 * a * c, 4 * b * c])
            self.dofs = self.local_ids
        else:
            mesh = space.mesh
            t, self.rule_weights = gauss_line(2 * order + 2)
            self.t = t
            ids = [mesh.edges[self.entities, 0].astype(np.int64), mesh.edges[self.entities, 1].astype(np.int64)]
            if order == 1:
                self.values = np.column_stack([1.0 - t, t])
            else:
                ids.append(mesh.n_points + self.entities)
                self.values = np.column_stack([(1.0 - t) * (1.0 - 2.0 * t), t * (2.0 * t - 1.0), 4.0 * t * (1.0 - t)])
            ids = np.stack(ids, axis=1)
            global_ids = space.full.global_ids
            found = np.minimum(np.searchsorted(global_ids, ids), len(global_ids) - 1)
            if not (global_ids[found] == ids).all():
                raise ValueError('BoundaryTrace: an edge dof is missing from the dof map')
            self.dofs = found
        self._mesh = None
        self._points = self._weights = self._normals = None

    def geometry(self, mesh) -> tuple:
        """(points (k, q, d), weights (k, q)) on mesh view `mesh` (kept while the same view is asked)."""
        if mesh is not self._mesh:
            if self.space.tetrahedral:
                corners = mesh.points[mesh.faces[self.entities]]                    # (k, 3, 3)
                points = np.einsum('qc,kcd->kqd', self.bary, corners)
                area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
                                            axis=1)
                weights = area[:, None] * self.rule_weights[None, :]
                normals = None
            else:
                points, lengths, tangents = edge_geometry(mesh, self.entities, self.t, self.space.geometry_order)
                weights = lengths * self.rule_weights[None, :]
                normals = np.stack([tangents[..., 1], -tangents[..., 0]], axis=-1)
            self._mesh, self._points, self._weights, self._normals = mesh, points, weights, normals
        return self._points, self._weights

    def normals(self, mesh) -> np.ndarray:
        """Unit normals (k, q, 2) of the edges (tangent turned -90 deg; triangles only)."""
        if self.space.tetrahedral:
            raise ValueError('BoundaryTrace.normals: triangles only')
        self.geometry(mesh)
        return self._normals

    def values_at(self, vector, field) -> np.ndarray:
        """(k, q) trace of field `field` of the interleaved vector."""
        local = vector[self.space.unknowns(self.dofs, field)]
        return local @ self.values.T

    def residual(self, target, mesh, field, density) -> None:
        """target += sum_q w density phi_i on the unknowns of field `field` (density (k, q))."""
        _, weights = self.geometry(mesh)
        local = np.einsum('kq,qi->ki', density * weights, self.values)
        target += np.bincount(self.space.unknowns(self.dofs, field).ravel(), weights=local.ravel(),
                              minlength=self.space.n_unknowns)

    def jacobian_blocks(self, mesh, field_row, field_column, coefficient) -> tuple:
        """(scalar entity dofs (k, r), blocks (k, N r, N r)) of sum_q w coefficient phi_i phi_j coupling row field
        field_row to column field field_column (coefficient (k, q)): FixedPatternCsr.add_elements input."""
        _, weights = self.geometry(mesh)
        scalar = np.einsum('kq,qi,qj->kij', coefficient * weights, self.values, self.values)
        count = self.space.n_fields
        k, r = scalar.shape[:2]
        blocks = np.zeros((k, r, count, r, count))
        blocks[:, :, field_row, :, field_column] = scalar
        return self.dofs, blocks.reshape(k, r * count, r * count)
