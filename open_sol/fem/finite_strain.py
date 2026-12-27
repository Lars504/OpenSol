"""Total-Lagrangian kernels of the 2D nonlinear solid on triangle meshes (physics/mechanics/nonlinear_solid.py):
quadrature-point deformation gradients in the reduced form F = (F_xx, F_xy, F_yx, F_yy, F_zz) (planar: F_zz = 1;
axisymmetric (r, z) whole rings: F_zz = 1 + u_r / R), the internal force int G^T P dV and tangent int G^T A G dV of
first Piola-Kirchhoff stresses P and moduli A = dP / dF at the points (any material model: the caller's), the
consistent mass and the point-to-element means, all on one fixed CSR pattern (fixed_pattern.FixedPatternCsr) reused by
every Newton iteration. Host numpy; vector dofs interleaved 2 d + component as fem.elasticity. kernel_parts() hands the
same point data to the device kernels (mechanics finite_strain_kernels.py)."""
# G (m, q, 5, 2 n) maps element dofs to the five F components: rows (xx, xy) act on u_x with dN/dX, dN/dY, rows (yx,
# yy) on u_y, row zz on u_r with N / R (axisymmetric). G is rebuilt per call from the cached gradients (never stored:
# 60 doubles per point for P2). Points are numbered group by group (offsets), so history arrays of the material
# models are (n_points, ...) in that order. Rule degree: 2 (P1) / 4 (P2) planar, AXISYMMETRIC_DEGREE axisymmetric;
# curved P2 elements take fem.assembly's curved rule.
from collections import namedtuple

import numpy as np

from .assembly import _element_groups
from .elasticity import AXISYMMETRIC_DEGREE, COMPONENTS, RING, vector_dofs
from .elements import element_geometry, lagrange_basis, physical_gradients
from .fixed_pattern import FixedPatternCsr, scatter_add

REDUCED = 5

# one element kind of a device element kernel (host arrays, C-contiguous): dofs (m, n) int32 scalar dofs, elements
# (m,) mesh elements, table = basis gradients at the q rule points: the reference ones (q, n, 3) with inverse J^-1 (m,
# 3, 3), or physical ones (m, q, n, 2) with inverse None; weights (m, q); hoop (m, q, n) N_a / R or None; offset of its
# first point (points e q + p in element order); chunks [(first, last + 1 element, pattern group index), ...]
KernelPart = namedtuple('KernelPart', 'dofs elements table inverse weights hoop offset chunks')


class FiniteStrainAssembler:
    """Point data of one solid dof map (fem.dofs.DofMap of the solid elements) and its fixed tangent pattern; extra_groups:
    vector dof arrays (k, r) of further blocks summed on the same pattern (contact edges), added by add_blocks with
    group index len(groups) + j."""

    def __init__(self, dofs, axisymmetric, free=None, extra_groups=()):
        self.dofs = dofs
        self.axisymmetric = bool(axisymmetric)
        self.n_vector = COMPONENTS * dofs.n_dofs
        degree = AXISYMMETRIC_DEGREE if self.axisymmetric else 2 * dofs.order
        self.groups = []   # (positions, basis (q, n), gradients (m, q, n, 2), weights (m, q), radius (m, q), dofs, offset)
        offset = 0
        for positions, rule in _element_groups(dofs, degree):
            geometry = element_geometry(dofs.mesh, dofs.elements[positions], rule.points, dofs.geometry_order)
            basis, reference_gradients = lagrange_basis(dofs.order, rule.points)
            gradients = np.ascontiguousarray(physical_gradients(reference_gradients, geometry.inverse))
            weights = rule.weights[None, :] * geometry.determinant
            radius = np.array(geometry.points[..., 0], dtype=np.float64)
            if self.axisymmetric:
                if np.any(radius <= 0.0):
                    raise ValueError('nonlinear solid: an axisymmetric quadrature point at r <= 0 (the drawing must '
                                     'lie in x >= 0)')
                weights = weights * RING * radius
            self.groups.append((positions, basis, gradients, np.ascontiguousarray(weights), radius,
                                vector_dofs(dofs.element_dofs[positions]), offset))
            offset += gradients.shape[0] * gradients.shape[1]
        self.n_points = offset
        self.n_groups = len(self.groups)
        self._free = None if free is None else np.array(free, dtype=bool)
        self.pattern = FixedPatternCsr(self.n_vector, [group[5] for group in self.groups] + list(extra_groups),
                                       free=free)

    # ---- points ----
    def point_elements(self) -> np.ndarray:
        """(n_points,) mesh element of every point."""
        return np.concatenate([np.repeat(self.dofs.elements[group[0]], group[2].shape[1]) for group in self.groups])

    def kernel_parts(self) -> list:
        """[KernelPart] of the groups, one pattern group each (point numbering of this assembler)."""
        parts = []
        for index, (positions, basis, gradients, weights, radius, _, offset) in enumerate(self.groups):
            hoop = np.ascontiguousarray(basis[None, :, :] / radius[..., None]) if self.axisymmetric else None
            parts.append(KernelPart(np.ascontiguousarray(self.dofs.element_dofs[positions], dtype=np.int32),
                                    self.dofs.elements[positions], gradients, None, weights, hoop, offset,
                                    [(0, len(weights), index)]))
        return parts

    def _operator(self, group) -> np.ndarray:
        """G (m, q, 5, 2 n) of a group."""
        _, basis, gradients, _, radius, _, _ = group
        m, q, n, _ = gradients.shape
        operator = np.zeros((m, q, REDUCED, COMPONENTS * n))
        operator[..., 0, 0::2] = gradients[..., 0]
        operator[..., 1, 0::2] = gradients[..., 1]
        operator[..., 2, 1::2] = gradients[..., 0]
        operator[..., 3, 1::2] = gradients[..., 1]
        if self.axisymmetric:
            operator[..., 4, 0::2] = basis[None, :, :] / radius[..., None]
        return operator

    def deformation(self, displacement) -> np.ndarray:
        """(n_points, 5) reduced F of a solid-map displacement (flat (2 n,) or (n, 2))."""
        displacement = np.asarray(displacement, dtype=np.float64).reshape(self.dofs.n_dofs, COMPONENTS)
        result = np.empty((self.n_points, REDUCED))
        for group in self.groups:
            positions, basis, gradients, _, radius, _, offset = group
            local = displacement[self.dofs.element_dofs[positions]]   # (m, n, 2)
            gradient = np.einsum('mni,mqnj->mqij', local, gradients)
            count = gradient.shape[0] * gradient.shape[1]
            block = result[offset:offset + count]
            block[:, 0] = 1.0 + gradient[..., 0, 0].ravel()
            block[:, 1] = gradient[..., 0, 1].ravel()
            block[:, 2] = gradient[..., 1, 0].ravel()
            block[:, 3] = 1.0 + gradient[..., 1, 1].ravel()
            if self.axisymmetric:
                block[:, 4] = 1.0 + (np.einsum('qn,mn->mq', basis, local[..., 0]) / radius).ravel()
            else:
                block[:, 4] = 1.0
        return result

    def force(self, stress) -> np.ndarray:
        """(2 n,) int G^T P dV of first Piola-Kirchhoff stresses P (n_points, 5)."""
        force = np.zeros(self.n_vector)
        for group in self.groups:
            _, _, gradients, weights, _, local_dofs, offset = group
            m, q = weights.shape
            weighted = stress[offset:offset + m * q].reshape(m, q, REDUCED) * weights[..., None]
            operator = self._operator(group)
            scatter_add(force, local_dofs, np.einsum('mqai,mqa->mi', operator, weighted))
        return force

    def tangent_data(self, moduli, scale=1.0, data=None) -> np.ndarray:
        """Pattern data (nnz,) of scale x int G^T A G dV (moduli A (n_points, 5, 5)), added to `data` when given."""
        data = self.pattern.zeros() if data is None else data
        for index, group in enumerate(self.groups):
            _, _, _, weights, _, _, offset = group
            m, q = weights.shape
            operator = self._operator(group)
            stiff = np.matmul(moduli[offset:offset + m * q].reshape(m, q, REDUCED, REDUCED), operator)
            weighted = (operator * (scale * weights)[..., None, None]).reshape(m, q * REDUCED, -1)
            self.pattern.add(data, index, weighted.transpose(0, 2, 1) @ stiff.reshape(m, q * REDUCED, -1))
        return data

    def mass_data(self, density) -> np.ndarray:
        """Pattern data of the consistent mass int rho N_a N_b dV I2 (density per mesh element [kg/m^3])."""
        data = self.pattern.zeros()
        for index, (positions, basis, _, weights, _, _, _) in enumerate(self.groups):
            rho = np.asarray(density, dtype=np.float64)[self.dofs.elements[positions]]
            products = (basis[:, :, None] * basis[:, None, :]).reshape(len(basis), -1)
            scalar = ((weights * rho[:, None]) @ products).reshape(len(positions), basis.shape[1], basis.shape[1])
            blocks = np.zeros((len(positions), COMPONENTS * basis.shape[1], COMPONENTS * basis.shape[1]))
            for component in range(COMPONENTS):
                blocks[:, component::COMPONENTS, component::COMPONENTS] = scalar
            self.pattern.add(data, index, blocks)
        return data

    def body_force(self, force_x, force_y) -> np.ndarray:
        """(2 n,) int f N dV of a body force per unit reference volume (per mesh element arrays [N/m^3])."""
        result = np.zeros(self.n_vector)
        for positions, basis, _, weights, _, local_dofs, _ in self.groups:
            elements = self.dofs.elements[positions]
            local = np.zeros((len(positions), basis.shape[1], COMPONENTS))
            for component, values in enumerate((force_x, force_y)):
                local[..., component] = (weights * np.asarray(values, dtype=np.float64)[elements][:, None]) @ basis
            scatter_add(result, local_dofs, local.reshape(len(positions), -1))
        return result

    def element_means(self, values) -> np.ndarray:
        """(n_elements of the mesh, ...) weighted means of point values (n_points, ...) per solid element (0 elsewhere)."""
        values = np.asarray(values, dtype=np.float64)
        result = np.zeros((self.dofs.mesh.n_elements,) + values.shape[1:])
        for positions, _, _, weights, _, _, offset in self.groups:
            m, q = weights.shape
            local = values[offset:offset + m * q].reshape((m, q) + values.shape[1:])
            share = weights / weights.sum(axis=1, keepdims=True)
            result[self.dofs.elements[positions]] = np.einsum('mq,mq...->m...', share, local)
        return result

    def set_extra_groups(self, extra_groups) -> None:
        """Rebuild only the pattern with other extra groups (contact candidates changed); the point data stay. Data
        arrays of the old pattern (mass, damping) are invalid afterwards: the caller recomputes them."""
        self.pattern = FixedPatternCsr(self.n_vector, [group[5] for group in self.groups] + list(extra_groups),
                                       free=self._free)

    def add_blocks(self, data, extra_index, blocks, members=None) -> None:
        """data += blocks (k, r, r) of extra group `extra_index` (constructor extra_groups order); members: the k rows of
        the group they belong to (None: all of them)."""
        self.pattern.add(data, self.n_groups + int(extra_index), blocks, elements=members)
