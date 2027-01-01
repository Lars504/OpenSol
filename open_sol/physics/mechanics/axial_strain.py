"""Generalized plane strain of the nonlinear 2D solid: AxialStrain holds the free terms of eps_zz = e0 + e1 x + e2 y,
their balance with the axial force and the two bending moments, and the bordered Newton solve. Names and signs of the
linear solids (generalized_plane_strain.py). Host numpy."""
# Kinematics: F_zz = 1 + sum_k e_k h_k(X) with h = 1, (x - x_ref) / L, (y - y_ref) / L of the undeformed section (L:
# half the window's diagonal, so the e_k are strains of one size). The section stays plane and the out-of-plane shear of
# a bent body is left out, as in the linear solids.
# Balance per term, the work conjugate of e_k: g_k = int P_zz h_k dA - target_k = 0, with the targets of the force and
# moments (condition_targets). Newton on (u, e):
#   [ K    B ] [du]     [r]        B_k = int G^T A_(.,zz) h_k dA,  C_km = int h_k A_zz,zz h_m dA
#   [ B^T  C ] [de] = - [g]
# solved with the factor of K: Y = K^-1 B, (C - B^T Y) de = -g - B^T K^-1 (-r), du = K^-1 (-r) - Y de, one back
# substitution more per term. K keeps its pattern and its order. C - B^T Y is positive definite where the whole tangent
# is and K is.
import math
from types import SimpleNamespace

import numpy as np

from .generalized_plane_strain import BENDING_TERMS, condition_targets, terms_about_origin

ZZ = 4   # row of F_zz in the assembler's reduced F (fem.finite_strain)


class AxialStrain:
    """See the module docstring. axial_force [N] and moments (M_x, M_y) [N m] about the drawing origin over the drawn
    section; bending: a BENDING_TERMS choice. values: the committed (len(terms),) e_k."""

    def __init__(self, mesh, bending='xy', axial_force=0.0, moments=(0.0, 0.0)):
        self.terms = BENDING_TERMS[bending]
        x0, y0, x1, y1 = mesh.window
        self._geometry = SimpleNamespace(reference=(0.5 * (x0 + x1), 0.5 * (y0 + y1)))
        self.length = 0.5 * float(np.hypot(x1 - x0, y1 - y0))
        targets = condition_targets(self._geometry, float(axial_force), *(float(moment) for moment in moments))
        if not np.all(np.isfinite(targets)):
            raise ValueError('generalized plane strain: axial_force and the bending moments must be finite')
        self.targets = np.array([targets[term] / (self.length if term else 1.0) for term in self.terms])
        self.values = np.zeros(len(self.terms))

    def bind(self, assembler) -> None:
        """The quadrature points of an assembler; no strain."""
        points = assembler.point_positions() - self._geometry.reference
        self._shapes = np.stack([np.ones(len(points)) if term == 0 else points[:, term - 1] / self.length
                                 for term in self.terms], axis=1)
        self._weights = assembler.point_weights()
        self._assembler = assembler
        self.values = np.zeros(len(self.terms))

    def strain_terms(self) -> tuple:
        """(e0, e1, e2) of eps_zz = e0 + e1 x + e2 y [1, 1/m, 1/m] with x, y of the drawing."""
        coefficients = np.zeros(3)
        for term, value in zip(self.terms, self.values):
            coefficients[term] = value / (self.length if term else 1.0)
        return terms_about_origin(self._geometry, coefficients)

    def add_to(self, deformation, values) -> None:
        """deformation (N, 5) += the out-of-plane strain of the terms `values`."""
        deformation[:, ZZ] += self._shapes @ values

    def balance(self, first, scale, thermal_first) -> tuple:
        """(g (k,), its size (k,): the larger of the stresses, the held-back thermal stresses (or None) and the
        targets) [N] at stresses P (N, 5), the targets x scale."""
        weighted = self._weights[:, None] * self._shapes
        sizes = np.abs(weighted)
        targets = scale * self.targets
        size = np.maximum(sizes.T @ np.abs(first[:, ZZ]), np.abs(targets))
        if thermal_first is not None:
            size = np.maximum(size, sizes.T @ np.abs(thermal_first[:, ZZ]))
        return weighted.T @ first[:, ZZ] - targets, size

    def force_scale(self, cauchy) -> float:
        """sqrt(int stress_zz^2 dA) [N/m] of point stresses (N, 3, 3): the size (2-norm) of the nodal forces such a
        stress would give in the plane. A section that only its axial force or moments load has none of its own, and
        its residual would be measured against round-off."""
        return math.sqrt(float(self._weights @ np.square(cauchy[:, 2, 2])))

    def border(self, moduli) -> tuple:
        """(B (n, k), C (k, k)) of point tangents A (N, 5, 5)."""
        coupling = np.stack([self._assembler.force(moduli[:, :, ZZ] * self._shapes[:, term, None])
                             for term in range(len(self.terms))], axis=1)
        weighted = (self._weights * moduli[:, ZZ, ZZ])[:, None] * self._shapes
        return coupling, self._shapes.T @ weighted

    @staticmethod
    def bordered_update(update, solve, coupling, corner, balance) -> tuple:
        """(du, de) of the bordered system (module header) from update = K^-1 (-r), solve(rhs) = K^-1 rhs on the free
        dofs, B there, C and g; LinAlgError where the border is singular."""
        responses = np.stack([solve(column) for column in coupling.T], axis=1)
        values = np.linalg.solve(corner - coupling.T @ responses, -balance - coupling.T @ update)
        return update - responses @ values, values
