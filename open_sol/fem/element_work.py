"""Work of each element of a solid: u . K_e v, v . f_e of a stress load, a body force or a mass times an acceleration,
and the strain at the element centres with its transpose. The elements' shares of the matrices and loads of
fem.elasticity / fem.elasticity3d (same rules, so their sum over the elements is that of the assembled ones, curved
elements included): what the density gradient of a structural design needs instead of element matrices. Host numpy."""
# Voigt rows as the assemblers' (planar xx, yy, g; axisymmetric rr, zz, tt, g with whole rings; 3D six rows). Vectors
# are flat nodal ones (n_dofs x components) on the dof map; results are per mesh element, 0 off the selected ones.
from types import SimpleNamespace

import numpy as np

from .assembly import CHUNK_ELEMENTS, _degree, _element_groups
from .assembly3d import _element_list, _rule_degree, _volume_weights, point_chunks_3d, rule_chunks_3d
from .elasticity import AXISYMMETRIC_DEGREE, CENTROID, _operator_at, vector_dofs
from .elasticity3d import strain_operator_3d, vector_dofs_3d
from .elements import lagrange_values
from .elements3d import lagrange_basis_3d, piola_vectors_3d
from .fixed_pattern import scatter_add

_CENTRE_RULE = SimpleNamespace(points=CENTROID, weights=np.ones(1))
_CENTRE_3D = np.full((1, 3), 0.25)


class ElementWork:
    """The passes over `elements` (bool per mesh element) of a solid's Lagrange dof map: a 2D DofMap (planar per metre
    of depth, or axisymmetric whole rings) or a DofMap3D."""

    def __init__(self, dofs, elements, axisymmetric=False):
        self.dofs = dofs
        self.dimensions = int(dofs.mesh.points.shape[1])
        self.axisymmetric = bool(axisymmetric)
        self.n_elements = int(dofs.mesh.n_elements)
        self.selected = np.asarray(elements, dtype=bool)
        if self.selected.shape != (self.n_elements,):
            raise ValueError(f'ElementWork: the mask has shape {self.selected.shape}, expected ({self.n_elements},)')
        if self.axisymmetric and self.dimensions == 3:
            raise ValueError('ElementWork: axisymmetric needs a 2D mesh')

    # ---- passes: (mesh elements (m,), vector dofs (m, r), basis (q, n), strain operator (m, q, k, r), weights (m, q))
    def _rule_degree(self, kind) -> int:
        """The rule degree of the assembler of `kind` ('stiffness', 'stress', 'body', 'mass')."""
        order = self.dofs.order
        if self.dimensions == 3:
            return _rule_degree({'stiffness': 2 * order - 2, 'stress': order - 1, 'body': order + 2,
                                 'mass': 2 * order}[kind], None)
        if kind == 'mass':
            return _degree(self.dofs, int(self.axisymmetric))
        if kind == 'body':
            return min(2 * order + 2 + int(self.axisymmetric), AXISYMMETRIC_DEGREE)
        if self.axisymmetric:
            return AXISYMMETRIC_DEGREE
        return max(2 * order - 2 if kind == 'stiffness' else 2 * order - 1, 2)

    def _passes(self, kind):
        dofs = self.dofs
        if self.dimensions == 3:
            elements = _element_list(dofs.mesh, self.selected)
            for chunk, geometry, rule in rule_chunks_3d(dofs, elements, self._rule_degree(kind)):
                values, reference_gradients = lagrange_basis_3d(dofs.order, rule.points)
                yield (chunk, vector_dofs_3d(dofs.element_dofs[chunk]), values,
                       strain_operator_3d(piola_vectors_3d(reference_gradients, geometry)),
                       _volume_weights(geometry, rule))
            return
        for positions, rule in _element_groups(dofs, self._rule_degree(kind)):
            positions = positions[self.selected[dofs.elements[positions]]]
            if positions.size:
                _, operator, weights = _operator_at(dofs, positions, rule, self.axisymmetric)
                yield (dofs.elements[positions], vector_dofs(dofs.element_dofs[positions]),
                       lagrange_values(dofs.order, rule.points), operator, weights)

    def _centres(self):
        """(mesh elements, vector dofs, strain operator (m, k, r)) at the element centres."""
        dofs = self.dofs
        if self.dimensions == 3:
            _, reference_gradients = lagrange_basis_3d(dofs.order, _CENTRE_3D)
            for chunk, geometry in point_chunks_3d(dofs, _element_list(dofs.mesh, self.selected), _CENTRE_3D):
                yield (chunk, vector_dofs_3d(dofs.element_dofs[chunk]),
                       strain_operator_3d(piola_vectors_3d(reference_gradients, geometry))[:, 0])
            return
        listed = np.flatnonzero(self.selected[dofs.elements])
        for start in range(0, listed.size, CHUNK_ELEMENTS):
            positions = listed[start:start + CHUNK_ELEMENTS]
            _, operator, _ = _operator_at(dofs, positions, _CENTRE_RULE, self.axisymmetric)
            yield dofs.elements[positions], vector_dofs(dofs.element_dofs[positions]), operator[:, 0]

    # ---- works ----
    def stiffness(self, material, first, second) -> np.ndarray:
        """first . K_e second per element; material(elements) -> (m, k, k) Voigt stiffness."""
        result = np.zeros(self.n_elements)
        for elements, rows, _, operator, weights in self._passes('stiffness'):
            left = np.einsum('mqkr,mr->mqk', operator, first[rows])
            right = np.einsum('mqkr,mr->mqk', operator, second[rows])
            result[elements] = np.einsum('mqk,mkl,mql,mq->m', left, material(elements), right, weights, optimize=True)
        return result

    def stress(self, stress, vector) -> np.ndarray:
        """vector . int B^T s dV per element of a stress s constant per element ((n_elements, k); the thermal load)."""
        result = np.zeros(self.n_elements)
        for elements, rows, _, operator, weights in self._passes('stress'):
            strain = np.einsum('mqkr,mr->mqk', operator, vector[rows])
            result[elements] = np.einsum('mqk,mk,mq->m', strain, stress[elements], weights)
        return result

    def body(self, force, vector) -> np.ndarray:
        """vector . int f N dV per element of a body force density f (n_elements, components) [N/m^3]."""
        result = np.zeros(self.n_elements)
        for elements, rows, values, _, weights in self._passes('body'):
            local = vector[rows].reshape(len(elements), -1, self.dimensions)
            result[elements] = np.einsum('mq,qn,mnc,mc->m', weights, values, local, force[elements], optimize=True)
        return result

    def mass(self, density, first, second) -> np.ndarray:
        """first . M_e second per element of the consistent mass of `density` (n_elements,) [kg/m^3]."""
        result = np.zeros(self.n_elements)
        for elements, rows, values, _, weights in self._passes('mass'):
            left, right = (np.einsum('qn,mnc->mqc', values, vector[rows].reshape(len(elements), -1, self.dimensions))
                           for vector in (first, second))
            result[elements] = density[elements] * np.einsum('mqc,mqc,mq->m', left, right, weights)
        return result

    # ---- strain at the element centres ----
    def centre_strains(self, vector) -> np.ndarray:
        """(n_elements, k) Voigt strain of the nodal `vector` at the element centres."""
        result = None
        for elements, rows, operator in self._centres():
            strain = np.einsum('mkr,mr->mk', operator, vector[rows])
            if result is None:
                result = np.zeros((self.n_elements, strain.shape[1]))
            result[elements] = strain
        if result is None:
            raise ValueError('ElementWork: no element selected')
        return result

    def centre_strains_transposed(self, values) -> np.ndarray:
        """The nodal vector g with g . v = sum over the elements of values (n_elements, k) . centre_strains(v)."""
        result = np.zeros(self.dofs.n_dofs * self.dimensions)
        for elements, rows, operator in self._centres():
            scatter_add(result, rows, np.einsum('mkr,mk->mr', operator, values[elements]))
        return result
