"""Shape derivatives of the electrostatic energy U = 1/2 int grad phi . eps grad phi on straight triangles / tetrahedra
whose vertices move: nodal forces, their derivative with the vertices at fixed phi and the mixed derivative with phi."""
# phi keeps its nodal coefficients while the vertices X move (the energy of the finite element field, so forces and
# stiffnesses below are exact derivatives of the discrete energy, not a surface integral of the Maxwell stress).
# With lam_k the constant barycentric gradients, g = grad phi, D = eps g (eps fixed per element), element integrals
#   A = int g . D,  B[c, j] = int g_c D_j,  C[c, d] = int g_c g_d,  p_l(d) = int g_d (lam_l . D):
#   dU/dX_kc            = 1/2 lam_kc A - sum_j lam_kj B[c, j]
#   d2U/dX_kc dX_ld     = 1/2 A (lam_kc lam_ld - lam_kd lam_lc) - lam_kc p_l(d) - lam_ld p_k(c)
#                         + C[c, d] lam_k . eps lam_l + lam_lc p_k(d) + lam_kd p_l(c)
#   d2U/dX_kc dphi_i    = int [lam_kc grad N_i . D - d_c N_i (lam_k . D) - g_c lam_k . eps grad N_i]
# (from grad -> F^-T grad, dx -> det F dx, F = I + sum_k dX_k lam_k^T). At fixed electrode voltages the force on the
# structure is +dU/dX (it raises the capacitance).
import numpy as np

from .elements import lagrange_basis
from .elements3d import lagrange_basis_3d
from .quadrature import triangle_rule
from .quadrature3d import tetrahedron_rule

_CHUNK = 20000   # elements per vectorised pass


class InvertedElements(RuntimeError):
    """Elements turned over or collapsed by the vertex motion."""


class FieldElements:
    """Straight simplices `cells` (m, d + 1 vertex ids) with the Lagrange P1 / P2 dofs `element_dofs` (m, n) of a scalar
    potential and a constant symmetric tensor eps (m, d, d) each; move(points) sets the vertices, force / derivatives
    evaluate there. reference_points: the vertices whose element orientation must be kept."""

    def __init__(self, cells, element_dofs, tensor, order, reference_points, n_dofs):
        self.cells = np.asarray(cells, dtype=np.int64)
        self.element_dofs = np.asarray(element_dofs, dtype=np.int64)
        self.tensor = np.asarray(tensor, dtype=np.float64)
        self.dimension = self.cells.shape[1] - 1
        self.n_points = len(reference_points)
        self.n_dofs = int(n_dofs)
        degree = max(2 * (int(order) - 1), 1)   # products of two gradients
        if self.dimension == 3:
            rule = tetrahedron_rule(degree)
            self._reference = np.asarray(lagrange_basis_3d(order, rule.points)[1])
        else:
            rule = triangle_rule(degree)
            self._reference = np.asarray(lagrange_basis(order, rule.points)[1])
        self._weights = np.asarray(rule.weights)
        if self.element_dofs.shape != (len(self.cells), self._reference.shape[1]):
            raise ValueError(f'FieldElements: element dofs {self.element_dofs.shape}, expected ({len(self.cells)}, '
                             f'{self._reference.shape[1]})')
        self._reference_det = self._spans(np.asarray(reference_points, dtype=np.float64))[1]
        self.gradients = self.measure_factor = None
        self.move(reference_points)

    def _spans(self, points) -> tuple:
        """(edge matrices (m, d, d): rows x_k - x_0, their determinants)."""
        corners = points[self.cells]
        spans = corners[:, 1:] - corners[:, :1]
        return spans, np.linalg.det(spans)

    def volume_ratio(self, points) -> np.ndarray:
        """(m,) deformed / reference measure (<= 0: inverted)."""
        return self._spans(np.asarray(points, dtype=np.float64))[1] / self._reference_det

    def move(self, points) -> None:
        """Vertices at `points` (n_points, d); InvertedElements when an element collapses or turns over."""
        points = np.asarray(points, dtype=np.float64)
        spans, det = self._spans(points)
        ratio = det / self._reference_det
        if ratio.size and not ratio.min() > 0.0:
            worst = int(np.argmin(ratio))
            raise InvertedElements(f'{int(np.sum(~(ratio > 0.0)))} field element(s) inverted by the deflection '
                                   f'(measure ratio {ratio[worst]:.3g} near '
                                   f'{np.array2string(points[self.cells[worst]].mean(axis=0), precision=4)} m)')
        inverse = np.linalg.inv(spans)                               # columns: grad xi_1 .. grad xi_d
        inner = np.swapaxes(inverse, 1, 2)
        self.gradients = np.concatenate([-inner.sum(axis=1, keepdims=True), inner], axis=1)   # (m, d + 1, d)
        self.measure_factor = np.abs(det)                            # dx = |det| dxi

    def _basis(self, part) -> np.ndarray:
        """grad N_i at the rule points (m, q, n, d)."""
        return np.einsum('qnr,mrc->mqnc', self._reference, self.gradients[part, 1:])

    def _chunks(self):
        for start in range(0, len(self.cells), _CHUNK):
            yield slice(start, min(start + _CHUNK, len(self.cells)))

    def field_magnitude(self, phi) -> np.ndarray:
        """(m,) root-mean-square |grad phi| per element."""
        result = np.empty(len(self.cells))
        weights = self._weights / self._weights.sum()
        for part in self._chunks():
            field = np.einsum('mqnc,mn->mqc', self._basis(part), phi[self.element_dofs[part]])
            result[part] = np.sqrt(np.einsum('mqc,mqc,q->m', field, field, weights))
        return result

    def force(self, first, second=None) -> np.ndarray:
        """(n_points, d) bilinear force f(first, second): f(phi, phi) = dU/dX of the potential phi (second None), so
        f(a + V b, a + V b) = f(a, a) + 2 V f(a, b) + V^2 f(b, b)."""
        total = np.zeros((self.n_points, self.dimension))
        for part in self._chunks():
            basis = self._basis(part)
            dofs = self.element_dofs[part]
            tensor = self.tensor[part]
            weights = self._weights * self.measure_factor[part, None]
            g = np.einsum('mqnc,mn->mqc', basis, first[dofs])
            h = g if second is None else np.einsum('mqnc,mn->mqc', basis, second[dofs])
            flux_g = np.einsum('mcd,mqd->mqc', tensor, g)
            flux_h = flux_g if second is None else np.einsum('mcd,mqd->mqc', tensor, h)
            energy = np.einsum('mqc,mqc,mq->m', g, flux_h, weights)
            stress = np.einsum('mqc,mqj,mq->mcj', g, flux_h, weights)
            if second is not None:
                stress = 0.5 * (stress + np.einsum('mqc,mqj,mq->mcj', h, flux_g, weights))
            gradients = self.gradients[part]
            local = 0.5 * gradients * energy[:, None, None] - np.einsum('mkj,mcj->mkc', gradients, stress)
            cells = self.cells[part].ravel()
            for component in range(self.dimension):
                total[:, component] += np.bincount(cells, local[..., component].ravel(), minlength=self.n_points)
        return total

    def derivatives(self, phi) -> tuple:
        """Host CSR (d2U/dX2 at fixed phi (d n_points square), d2U/dX dphi (d n_points, n_dofs)) at the potential phi;
        vertex unknown: d x node + component."""
        from scipy.sparse import coo_matrix
        d = self.dimension
        corners = d + 1
        size = d * corners
        n_vertex = d * self.n_points
        second_blocks, mixed_blocks = [], []
        for part in self._chunks():
            basis = self._basis(part)
            tensor = self.tensor[part]
            lam = self.gradients[part]
            weights = self._weights * self.measure_factor[part, None]
            g = np.einsum('mqnc,mn->mqc', basis, phi[self.element_dofs[part]])
            flux = np.einsum('mcd,mqd->mqc', tensor, g)
            energy = np.einsum('mqc,mqc,mq->m', g, flux, weights)
            products = np.einsum('mqc,mqd,mq->mcd', g, g, weights)
            normal = np.einsum('mkj,mqj->mqk', lam, flux)                        # lam_k . D
            p = np.einsum('mqd,mqk,mq->mkd', g, normal, weights)                 # p_k(d)
            conduct = np.einsum('mkc,mcd,mld->mkl', lam, tensor, lam)            # lam_k . eps lam_l
            block = 0.5 * (np.einsum('m,mkc,mld->mkcld', energy, lam, lam)
                           - np.einsum('m,mkd,mlc->mkcld', energy, lam, lam))
            block -= np.einsum('mkc,mld->mkcld', lam, p) + np.einsum('mld,mkc->mkcld', lam, p)
            block += np.einsum('mcd,mkl->mkcld', products, conduct)
            block += np.einsum('mlc,mkd->mkcld', lam, p) + np.einsum('mkd,mlc->mkcld', lam, p)
            second_blocks.append(block.reshape(-1, size, size))
            along = np.einsum('mqnc,mqc,mq->mn', basis, flux, weights)           # int grad N_i . D
            tensor_lam = np.einsum('mcd,mkd->mkc', tensor, lam)
            mixed = np.einsum('mkc,mn->mkcn', lam, along)
            mixed -= np.einsum('mqnc,mqk,mq->mkcn', basis, normal, weights)
            mixed -= np.einsum('mqc,mkd,mqnd,mq->mkcn', g, tensor_lam, basis, weights, optimize=True)
            mixed_blocks.append(mixed.reshape(-1, size, basis.shape[2]))
        vertex = (d * self.cells[:, :, None] + np.arange(d)).reshape(-1, size)
        dofs = self.element_dofs
        n_local = dofs.shape[1]
        second_values = np.concatenate(second_blocks) if second_blocks else np.zeros((0, size, size))
        mixed_values = np.concatenate(mixed_blocks) if mixed_blocks else np.zeros((0, size, n_local))
        second_matrix = coo_matrix((second_values.ravel(), (np.repeat(vertex, size, axis=1).ravel(),
                                                            np.tile(vertex, (1, size)).ravel())),
                                   shape=(n_vertex, n_vertex)).tocsr()
        mixed_matrix = coo_matrix((mixed_values.ravel(), (np.repeat(vertex, n_local, axis=1).ravel(),
                                                          np.tile(dofs, (1, size)).ravel())),
                                  shape=(n_vertex, self.n_dofs)).tocsr()
        return second_matrix, mixed_matrix
