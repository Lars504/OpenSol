"""Total-Lagrangian kernels of the 3D nonlinear solid on tetrahedron meshes (physics/mechanics/nonlinear_solid3d.py, the
fem.finite_strain analogue): quadrature-point deformation gradients in the full layout (F_iJ at 3 i + J), the internal
force int G^T P dV and tangent int G^T A G dV of first Piola-Kirchhoff stresses P (n_points, 9) and moduli A = dP / dF
(n_points, 9, 9) of any material model, the consistent mass and point-to-element means, all on one fixed block pattern
(fixed_pattern.kept_pattern, block 3) reused by every Newton iteration. Affine (straight) Lagrange P1 / P2 elements on
the full-mesh scalar map; host numpy, vector dofs interleaved 3 d + component as fem.elasticity3d."""
# Rules: P1 the one-point rule, P2 the 4-point degree-2 rule (exact for G^T C G of a constant C; the material models
# see 4 points per element), the mass its own exact degree 2 x order (affine reference mass x rho |det J|). Kept per
# element chunk (CHUNK_ELEMENTS): J^-1 (m, 3, 3) and w |det J| (m, q) only; the reference gradients (q, n, 3) are
# shared, so F and the force are one GEMM per chunk with the reference table and J^-1 applied by components, and the
# tangent builds G (m, q, 9, 3 n) per chunk (never kept) for one batched symmetric product
# (elasticity3d._symmetric_operator_blocks). Points are numbered element by element in the order of `elements`
# (sorted), q per element, so history arrays of the material models are (n_points, ...) in that order.
import numpy as np

from .assembly3d import CHUNK_ELEMENTS, _element_list, _reference_products
from .elasticity3d import COMPONENTS, _symmetric_operator_blocks, vector_dofs_3d
from .elements3d import lagrange_basis_3d, tetrahedron_geometry
from .fixed_pattern import FixedPatternCsr, kept_pattern, scatter_add
from .quadrature3d import tetrahedron_rule

FULL = 9                       # F_iJ at 3 i + J
RULE_DEGREES = {1: 1, 2: 2}    # stress / tangent rule per element order (one point, the 4-point degree-2 rule)


class FiniteStrainAssembler3D:
    """Point data of the solid `elements` (indices or bool mask) of a full-mesh Lagrange P1 / P2 DofMap3D and their
    fixed block tangent pattern restricted to `free` (bool over the 3 n vector dofs); extra_groups: scalar dof arrays
    (k, r) of further blocks (k, 3 r, 3 r) summed on the same pattern (contact faces of solid elements), added by
    add_blocks with group index len(chunks) + j. coupling_groups: some of them join dofs that share no element
    (interface layers, contact pairs): the pattern is built from every group instead of the kept element pattern."""

    def __init__(self, dofs, elements, free=None, extra_groups=(), coupling_groups=False):
        if dofs.family != 'lagrange' or dofs.order not in (1, 2):
            raise ValueError('FiniteStrainAssembler3D needs a Lagrange P1 / P2 DofMap3D')
        mesh = dofs.mesh
        if mesh.curved:
            raise ValueError('FiniteStrainAssembler3D: curved (P2 geometry) elements are not supported; mesh with '
                             'geometry_order 1')
        self.dofs = dofs
        self.order = dofs.order
        self.elements = _element_list(mesh, elements)
        if not len(self.elements):
            raise ValueError('FiniteStrainAssembler3D: no element')
        self.n_vector = COMPONENTS * dofs.n_dofs
        self.rule = tetrahedron_rule(RULE_DEGREES[self.order])
        self.n_rule = len(self.rule.weights)
        _, reference = lagrange_basis_3d(self.order, self.rule.points)          # (q, n, 3)
        n_local = reference.shape[1]
        # (n, q 3): column 3 p + a = d N_n / d xi_a at point p (the GEMM table of F); its transpose for the force
        self._reference_table = np.ascontiguousarray(reference.transpose(1, 0, 2).reshape(n_local, -1))
        self._reference = np.ascontiguousarray(reference)
        self.chunks = [self.elements[start:start + CHUNK_ELEMENTS]
                       for start in range(0, len(self.elements), CHUNK_ELEMENTS)]
        self._scalar_dofs = [dofs.element_dofs[chunk] for chunk in self.chunks]
        self._vector_dofs = [vector_dofs_3d(local) for local in self._scalar_dofs]
        self._geometry = []   # per chunk: (J^-1 (m, 3, 3), weights w |det J| (m, q))
        for chunk in self.chunks:
            geometry = tetrahedron_geometry(mesh, chunk)
            self._geometry.append((np.ascontiguousarray(geometry.inverse),
                                   np.abs(geometry.determinant)[:, None] * self.rule.weights[None, :]))
        self._offsets = np.concatenate([[0], np.cumsum([len(chunk) * self.n_rule for chunk in self.chunks])])
        self.n_points = int(self._offsets[-1])
        self.n_groups = len(self.chunks)
        self._free = free
        self.set_extra_groups(extra_groups, coupling_groups)

    def set_extra_groups(self, extra_groups, coupling_groups=True) -> None:
        """Rebuild only the pattern with other extra groups (constructor arguments; contact candidates changed); the
        point data stay. Data arrays of the old pattern (stiffness, mass, damping) are invalid afterwards."""
        groups = self._scalar_dofs + [np.asarray(group, dtype=np.int64) for group in extra_groups]
        if coupling_groups:
            self.pattern = FixedPatternCsr(self.n_vector, groups, free=self._free, block=COMPONENTS)
        else:
            self.pattern = kept_pattern(self.dofs.mesh, self.n_vector, self.dofs.element_dofs[self.elements],
                                        block=COMPONENTS, groups=groups, free=self._free)

    # ---- points ----
    def point_elements(self) -> np.ndarray:
        """(n_points,) mesh element of every point."""
        return np.repeat(self.elements, self.n_rule)

    def point_weights(self) -> np.ndarray:
        """(n_points,) reference volume [m^3] of every point."""
        return np.concatenate([weights.ravel() for _, weights in self._geometry])

    def _rows(self, index) -> slice:
        return slice(int(self._offsets[index]), int(self._offsets[index + 1]))

    def _physical(self, reference_values, inverse) -> np.ndarray:
        """(..., 3) d / dX_J = sum_a d / dxi_a (J^-1)_aJ of reference derivatives (m, ..., 3) by components."""
        shape = (len(inverse),) + (1,) * (reference_values.ndim - 2) + (3,)
        result = reference_values[..., 0, None] * inverse[:, 0, :].reshape(shape)
        for axis in (1, 2):
            result += reference_values[..., axis, None] * inverse[:, axis, :].reshape(shape)
        return result

    def deformation(self, displacement) -> np.ndarray:
        """(n_points, 9) F = I + grad u of a full-map displacement (flat (3 n,) or (n, 3))."""
        displacement = np.asarray(displacement, dtype=np.float64).reshape(self.dofs.n_dofs, COMPONENTS)
        result = np.empty((self.n_points, FULL))
        q = self.n_rule
        for index, (local_dofs, (inverse, _)) in enumerate(zip(self._scalar_dofs, self._geometry)):
            m = len(local_dofs)
            local = displacement[local_dofs].transpose(0, 2, 1).reshape(m * COMPONENTS, -1)   # (m 3, n)
            reference = (local @ self._reference_table).reshape(m, COMPONENTS, q, 3)          # d u_i / d xi_a
            gradient = self._physical(reference, inverse)                                    # (m, 3 i, q, 3 J)
            block = result[self._rows(index)].reshape(m, q, COMPONENTS, 3)
            block[...] = gradient.transpose(0, 2, 1, 3)
            for axis in range(3):
                block[..., axis, axis] += 1.0
        return result

    def force(self, stress) -> np.ndarray:
        """(3 n,) int G^T P dV of first Piola-Kirchhoff stresses P (n_points, 9)."""
        force = np.zeros(self.n_vector)
        q = self.n_rule
        for index, (local_dofs, (inverse, weights)) in enumerate(zip(self._vector_dofs, self._geometry)):
            m = len(local_dofs)
            weighted = (stress[self._rows(index)].reshape(m, q, COMPONENTS, 3) * weights[:, :, None, None])
            # T[m, i, q, a] = w |det J| sum_J P_iJ (J^-1)_aJ: the stress pulled to the reference derivatives
            pulled = weighted[..., 0, None] * inverse[:, None, None, :, 0]
            for axis in (1, 2):
                pulled += weighted[..., axis, None] * inverse[:, None, None, :, axis]
            table = pulled.transpose(0, 2, 1, 3).reshape(m * COMPONENTS, -1)                 # (m 3, q 3)
            local = (table @ self._reference_table.T).reshape(m, COMPONENTS, -1)              # (m, 3 i, n)
            scatter_add(force, local_dofs, local.transpose(0, 2, 1).reshape(m, -1))
        return force

    def _operator(self, index) -> np.ndarray:
        """G (m, q, 9, 3 n) of chunk index: row 3 i + J acts on dof 3 b + i with d N_b / d X_J."""
        inverse, _ = self._geometry[index]
        m = len(inverse)
        gradients = self._physical(np.broadcast_to(self._reference, (m,) + self._reference.shape), inverse)
        n_local = gradients.shape[2]
        operator = np.zeros((m, self.n_rule, FULL, COMPONENTS * n_local))
        transposed = gradients.transpose(0, 1, 3, 2)                                          # (m, q, 3 J, n)
        for component in range(COMPONENTS):
            operator[:, :, 3 * component:3 * component + 3, component::COMPONENTS] = transposed
        return operator

    def tangent_data(self, moduli, scale=1.0, data=None) -> np.ndarray:
        """Pattern data (nnz,) of scale x int G^T A G dV (moduli A (n_points, 9, 9), symmetric: the lower column groups
        multiplied, the rest mirrored), added to `data` when given."""
        data = self.pattern.zeros() if data is None else data
        q = self.n_rule
        for index, (_, weights) in enumerate(self._geometry):
            m = len(weights)
            operator = self._operator(index)
            product = np.matmul(moduli[self._rows(index)].reshape(m, q, FULL, FULL), operator)
            self.pattern.add(data, index, _symmetric_operator_blocks(operator, product, scale * weights))
        return data

    def mass_data(self, density) -> np.ndarray:
        """Pattern data of the consistent mass int rho N_a N_b dV I3 (density per mesh element [kg/m^3]; the affine
        reference mass at degree 2 x order, exact)."""
        data = self.pattern.zeros()
        density = np.asarray(density, dtype=np.float64)
        products = _reference_products(self.order, 2 * self.order, 'mass')
        n_local = self._reference.shape[1]
        for index, chunk in enumerate(self.chunks):
            scale = density[chunk] * np.abs(tetrahedron_geometry(self.dofs.mesh, chunk).determinant)
            scalar = (scale[:, None] * products[None, :]).reshape(len(chunk), n_local, n_local)
            blocks = np.zeros((len(chunk), COMPONENTS * n_local, COMPONENTS * n_local))
            for component in range(COMPONENTS):
                blocks[:, component::COMPONENTS, component::COMPONENTS] = scalar
            self.pattern.add(data, index, blocks)
        return data

    def element_means(self, values) -> np.ndarray:
        """(n_elements of the mesh, ...) means of point values (n_points, ...) per solid element (rule weights: |det J|
        is constant per element), 0 elsewhere."""
        values = np.asarray(values, dtype=np.float64)
        result = np.zeros((self.dofs.mesh.n_elements,) + values.shape[1:])
        share = self.rule.weights / self.rule.weights.sum()
        local = values.reshape((len(self.elements), self.n_rule) + values.shape[1:])
        result[self.elements] = np.einsum('q,mq...->m...', share, local)
        return result

    def element_volumes(self) -> np.ndarray:
        """(n_elements of the mesh,) volume [m^3] of the solid elements, 0 elsewhere."""
        result = np.zeros(self.dofs.mesh.n_elements)
        for chunk, (_, weights) in zip(self.chunks, self._geometry):
            result[chunk] = weights.sum(axis=1)
        return result

    def add_blocks(self, data, extra_index, blocks, members=None) -> None:
        """data += blocks (k, 3 r, 3 r) of extra group `extra_index` (constructor extra_groups order); members: the k
        rows of the group they belong to (None: all of them)."""
        self.pattern.add(data, self.n_groups + int(extra_index), blocks, elements=members)
