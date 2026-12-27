"""Energy that the stiffness-proportional damping beta K0 of a nonlinear solid takes out of the turning of its material
(nonlinear_solid.py, nonlinear_solid3d.py; dynamics with rayleigh_beta > 0): summed over the steps, reported where it
counts. It changes no result. Host numpy."""
# beta K0 is the stress P = beta C : dF/dt of the undeformed solid (C its reference moduli, isotropic for every
# hyperelastic law). dF/dt = (D + W) F with the spin W: a damping that knows the rotation does no work on W F, this one
# takes P : W F = W : (P F^T) per volume. A body turned rigidly by theta about one axis at the rate w loses
# beta 4 (lambda + mu) w^2 sin^2(theta) per volume. Second order in the displacement gradient, so vibrations of a body
# that does not turn give next to nothing. Midpoint of the step: dF/dt = (F1 - F0) / dt (Newmark: exactly the mean
# velocity's) at F = (F0 + F1) / 2, no further evaluation of the displacement.
# Yardstick: the largest kinetic energy + |work of the internal forces| of the run so far. The kinetic energy alone
# would report a slow bend, which has next to none.
# Points of small-strain laws are left out: those laws are not objective themselves (material_points header).
import numpy as np

from .constitutive import FULL

REPORTED_SHARE = 0.01   # loss / yardstick from which it is reported (NonlinearSolidPhysics.runtime_warnings)


class TurningLoss:
    """energy: the loss so far [J, planar J/m]; share: over the yardstick. rows: the points of hyperelastic laws (None:
    all), moduli (N, k, k) of every point at the reference state, weights (N,) their volumes."""

    def __init__(self, beta, rows, moduli, weights):
        self.rows = slice(None) if rows is None else rows
        last = 4 if moduli.shape[1] == FULL else 3   # yy
        scale = beta * weights[self.rows]
        self._lame = scale * moduli[self.rows, 0, last]
        self._shear = scale * moduli[self.rows, 1, 1]
        self.energy = self._work = self._largest = 0.0

    @property
    def share(self) -> float:
        return self.energy / self._largest if self._largest > 0.0 else 0.0

    def add_step(self, before, after, dt, work, kinetic) -> None:
        """One accepted step between the F rows before and after; work of the internal forces in it, kinetic energy at
        its end."""
        before, after = before[self.rows], after[self.rows]
        change, middle = after - before, 0.5 * (before + after)
        self.energy += float(np.sum(self._turning(change, middle))) / dt
        self._work += work
        self._largest = max(self._largest, kinetic + abs(self._work))

    def _turning(self, change, middle) -> np.ndarray:
        """(N,) dt^2 P : W F x volume."""
        if change.shape[1] != FULL:
            a, b, c, d, hoop = change.T
            xx, xy, yx, yy, _ = middle.T
            trace, shear = self._lame * (a + d + hoop), self._shear * (b + c)
            p, q = trace + 2.0 * self._shear * a, trace + 2.0 * self._shear * d
            moment = p * yx + shear * yy - shear * xx - q * xy                      # (P F^T)_xy - (P F^T)_yx
            spin = 0.5 * (b * xx - a * xy - c * yy + d * yx) / (xx * yy - xy * yx)   # W_xy, W = skew(dF F^-1)
            return spin * moment
        change, middle = change.reshape(-1, 3, 3), middle.reshape(-1, 3, 3)
        stress = self._shear[:, None, None] * (change + change.transpose(0, 2, 1))
        trace = self._lame * np.trace(change, axis1=1, axis2=2)
        for axis in range(3):
            stress[:, axis, axis] += trace
        moment = stress @ middle.transpose(0, 2, 1)
        velocity = change @ np.linalg.inv(middle)
        return sum(0.5 * (velocity[:, i, j] - velocity[:, j, i]) * (moment[:, i, j] - moment[:, j, i])
                   for i, j in ((0, 1), (0, 2), (1, 2)))
