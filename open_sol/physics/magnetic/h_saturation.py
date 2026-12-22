"""Saturable (nonlinear, isotropic, anhysteretic) permeability of both H formulations (h_formulation.py,
h_formulation3d.py): the magnetic term of the per-step functional over the saturating window elements, evaluated at the
points of a rule exact for their Whitney mass (planar triangles degree 2, axisymmetric degree 3 with the r weight in the
point weights, tetrahedra degree 2), vectorised over elements x points. Host numpy.

In the H formulation the magnetic term is the time derivative of B(H). Per step (dB/dt ~ (c0 B(H) - B_hist) / dt) the
field minimises, besides the linear elements' (c0 / 2 dt) h^T M h - h^T M hist / dt,

    Phi_mag(h) = (1 / dt) sum_q w_q [c0 W(H_q) - B_hist,q . H_q],

W the co-energy density int_0^|H| B dH (dW/dH = B(H) = mu(|H|) H; convex for a monotone curve), B_hist = w_n B(H_n) +
w_prev B(H_n-1) the BDF history of B, not of H (variable BDF2 differences the flux density). It enters only as sum_q
w_q W_k . B_hist,q, so the solvers keep that dof vector of each committed step (h_common: with the curve the step was
solved with, so a changed curve conserves B). Gradient (local forces) sum_q w_q W_k . (c0 B - B_hist) / dt; tangent
(c0 / dt) sum_q w_q W_i . D W_j with D = dB/dH = mu I + (mu_d - mu) n n^T
(n = H / |H|, mu the secant, mu_d the differential permeability: SPD while both are > 0); the stored magnetic energy
int H dB = H . B - W per point (not mu H^2 / 2). The curves: saturation.saturation_coenergy_terms (the J_s curve of
the initial mu_dc, closed form) and saturation.tabulated_coenergy_terms (bh_curve tables, H-indexed), exact where the
source curve is. With a constant curve the point sums equal the exact Whitney mass of h_formulation*."""
from collections import namedtuple

import numpy as np

from .saturation import refuse_curve_conflicts, saturation_coenergy_terms, tabulated_coenergy_terms

# Curve terms at the points (p, q): B (p, q, d), secant mu, differential mu_d, co-energy W, unit direction n (p, q, d)
CurvePoints = namedtuple('CurvePoints', 'flux secant differential coenergy direction')


def saturating_elements(label, permeability, polarization, tables) -> tuple:
    """(positions, curve index per position: -1 the J_s curve, k >= 0 tables[k]) of the saturating window elements:
    J_s > 0 with mu_dc > 1 (`permeability` (m, axes) relative, isotropic required there: ValueError), or under a
    bh_curve (`tables`: [(bool (m,), BHCurve)], a later table wins shared elements; a table beside J_s > 0 raises,
    refuse_curve_conflicts). polarization None: no J_s array."""
    count = permeability.shape[0]
    index = np.full(count, -2, dtype=np.int64)   # -2 linear
    if polarization is not None:
        if not np.isfinite(polarization).all():
            raise ValueError(f'{label}: saturation_polarization must be finite in every window element')
        closed = (polarization > 0.0) & (permeability[:, 0] > 1.0)
        if closed.any():
            axes = permeability[closed]
            if (np.abs(axes - axes[:, :1]) > 1e-12 * axes[:, :1]).any():
                raise ValueError(f'{label}: saturation_polarization needs an isotropic mu_dc (the curve B = mu(|H|) H '
                                 'has one co-energy of |H|): give one mu_dc; anisotropic saturation is not modelled')
            index[closed] = -1
    for number, (mask, _) in enumerate(tables):
        if polarization is not None:
            refuse_curve_conflicts(label, 'element',
                                   curve_and_polarization=bool((mask & (polarization > 0.0)).any()))
        index[mask] = number
    positions = np.flatnonzero(index > -2)
    return positions, index[positions]


class PointMass:
    """Geometry of a nonlinear magnetic term over p window elements with k Whitney dofs each and q points: element dofs
    (p, k), Whitney functions at the points (p, q, k, d) (edge signs included), point weights (p, q) (the element
    measure, x r axisymmetric). A subclass adds the law (terms, a record whose `flux` is B at the points)."""

    def __init__(self, positions, dofs, basis, weights):
        self.positions = np.asarray(positions, dtype=np.int64)
        self.dofs = dofs
        self.basis = basis
        self.weights = weights
        self._volumes = weights.sum(axis=1)

    def field(self, values) -> np.ndarray:
        """H at the points (p, q, d) of the edge circulations `values` (n_dofs,)."""
        return np.einsum('pk,pqkd->pqd', values[self.dofs], self.basis)

    def forces(self, point_values) -> np.ndarray:
        """sum_q w_q W_k . v_q (p, k) of point vectors v (p, q, d)."""
        return np.einsum('pq,pqkd,pqd->pk', self.weights, self.basis, point_values)

    def mean_flux(self, terms) -> np.ndarray:
        """Element means of B (p, d) (weighted by the point weights: axisymmetric r-weighted, as the P0 fields)."""
        return np.einsum('pq,pqd->pd', self.weights, terms.flux) / self._volumes[:, None]


class SaturableMass(PointMass):
    """The saturable magnetic term (PointMass geometry): per element the relative mu_dc (p,) and J_s (p,) of the J_s
    curve and the curve index (p,) (-1 the J_s curve, k the BHCurve tables[k])."""

    def __init__(self, positions, dofs, basis, weights, permeability, polarization, curve_index, tables, label):
        super().__init__(positions, dofs, basis, weights)
        self.label = label
        self._closed = np.flatnonzero(curve_index == -1)
        self._permeability = permeability[self._closed, None]
        self._polarization = polarization[self._closed, None] if self._closed.size else None
        self._tables = [(np.flatnonzero(curve_index == number), curve) for number, curve in enumerate(tables)]
        self._tables = [(rows, curve) for rows, curve in self._tables if rows.size]

    def terms(self, field) -> CurvePoints:
        """The curve at the point fields (p, q, d) (finite for finite H: both curves grow at most like mu0 |H| at large
        |H|)."""
        magnitude = np.sqrt(np.einsum('pqd,pqd->pq', field, field))
        secant, differential, coenergy = (np.empty_like(magnitude) for _ in range(3))
        rows = self._closed
        if rows.size:
            secant[rows], differential[rows], coenergy[rows] = saturation_coenergy_terms(
                magnitude[rows], self._permeability, self._polarization, np)
        for rows, curve in self._tables:
            secant[rows], differential[rows], coenergy[rows] = tabulated_coenergy_terms(magnitude[rows], curve, np)
        direction = field / np.where(magnitude > 0.0, magnitude, 1.0)[..., None]
        return CurvePoints(secant[..., None] * field, secant, differential, coenergy, direction)

    def tangent(self, terms) -> np.ndarray:
        """sum_q w_q W_i . D W_j (p, k, k), D = mu I + (mu_d - mu) n n^T (unscaled: x c0 / dt by the caller)."""
        weighted = self.basis * (self.weights * terms.secant)[..., None, None]
        blocks = np.einsum('pqid,pqjd->pij', weighted, self.basis)
        along = np.einsum('pqkd,pqd->pqk', self.basis, terms.direction)
        extra = (self.weights * (terms.differential - terms.secant))[..., None] * along
        return blocks + np.einsum('pqi,pqj->pij', extra, along)

    def stored_energy(self, field, terms) -> float:
        """int H dB = sum_q w_q (H . B - W) [J per depth unit / J]."""
        return float(np.einsum('pq,pq->', self.weights, np.einsum('pqd,pqd->pq', field, terms.flux) - terms.coenergy))

    def line_terms(self, field, change, flux, alpha) -> tuple:
        """(sum w dH . (B(H + alpha dH) - B(H)), sum w dH . D(H + alpha dH) dH) along the point change dH (p, q, d) from
        the point field H with flux B(H) (unscaled: x c0 / dt by the caller)."""
        terms = self.terms(field + alpha * change)
        first = float(np.einsum('pq,pqd,pqd->', self.weights, change, terms.flux - flux))
        along = np.einsum('pqd,pqd->pq', change, terms.direction)
        squared = np.einsum('pqd,pqd->pq', change, change)
        second = float(np.einsum('pq,pq->', self.weights,
                                 terms.secant * squared + (terms.differential - terms.secant) * along * along))
        return first, second
