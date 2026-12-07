"""Rotating-machine air gap of the planar transient magnetics: the moving band as an analytical annulus element
(the Fourier 'macro element' of Abdel-Razek, Coulomb, Feliachi and Sabonnadiere, IEEE Trans. Magn. 18 (1982) 655).
The mesh holds a rotor (inside r_inner), the band annulus (r_inner < r < r_outer, air: its elements are left out of the
FEM) and a stator (outside r_outer); the rotor mesh stays in its own frame and turns by theta(t) = theta0 + omega t.
In the band A_z solves Laplace exactly: A = u0(r) + Re sum_n z_n(r) exp(i n phi), z_n(r) = alpha r^n + beta r^-n fixed
by the Fourier coefficients of the P1 traces on the two circles (z_n = (1 / pi) int g exp(-i n phi) dphi, exact for
the piecewise-linear trace in phi; the rotor's turned by exp(-i n theta)), harmonics 1..N. Its energy
    E = sum_n (D11 |z1|^2 + 2 D12 Re(z1 conj z2) + D22 |z2|^2) / 2 + (2 pi nu0 / ln rho) (u2 - u1)^2 / 2,
    D11 = D22 = pi nu0 n (1 + q^2) / (1 - q^2),  D12 = -2 pi nu0 n q / (1 - q^2),  q = rho^-n,  rho = r_outer / r_inner,
gives a dense symmetric block on the circle dofs (the rotor-rotor and stator-stator parts do not depend on theta), and
the torque on the rotor -dE/dtheta = -thickness sum_n n D12 Im(z1 exp(-i n theta) conj z2) [N m] (the Maxwell stress
integral, r-independent in the band; Arkkio's band average gives the same value). Numpy only (scipy inside matrix)."""
import math

import numpy as np

from ...core.constants import MU0

_SERIES_LIMIT = 1e-2    # k L below which the ramp integral uses its series (cancellation of the closed form)


def _ramp(k, length):
    """int_0^L s exp(-i k s) ds for harmonics k (N, 1) and lengths L (n,): (N, n) complex."""
    kl = k * length
    closed = 1j * length * np.exp(-1j * kl) / k + (np.exp(-1j * kl) - 1.0) / k ** 2
    series = length ** 2 * (0.5 - 1j * kl / 3.0 - kl ** 2 / 8.0 + 1j * kl ** 3 / 30.0)
    return np.where(kl < _SERIES_LIMIT, series, closed)


def trace_projection(angles, harmonics) -> tuple:
    """(Z (N, n) complex, mean (n,)) of nodal values at `angles` [rad] on a circle, the trace linear in phi between
    neighbouring nodes (periodic): z = Z @ values for harmonics 1..N, the mean (1 / 2 pi) int g = mean @ values."""
    angles = np.mod(np.asarray(angles, dtype=np.float64), 2.0 * math.pi)
    order = np.argsort(angles)
    phi = angles[order]
    if phi.size < 3 or np.any(np.diff(phi) <= 0.0):
        raise ValueError('moving band: a circle needs >= 3 nodes at distinct angles')
    previous = np.roll(phi, 1)
    previous[0] -= 2.0 * math.pi
    following = np.roll(phi, -1)
    following[-1] += 2.0 * math.pi
    left, right = phi - previous, following - phi
    k = np.arange(1, int(harmonics) + 1, dtype=np.float64)[:, None]
    rising = np.exp(-1j * k * previous) * _ramp(k, left) / left
    falling = np.exp(-1j * k * following) * np.conj(_ramp(k, right)) / right
    projection = np.empty((int(harmonics), phi.size), dtype=np.complex128)
    projection[:, order] = (rising + falling) / math.pi
    mean = np.empty(phi.size)
    mean[order] = (left + right) / (4.0 * math.pi)
    return projection, mean


class MovingBand:
    """The band of one rotating machine: geometry and motion (centre [m], radii [m], speed [rpm], initial angle
    [deg], harmonics: 0 = half the nodes of the coarser circle), bound to the circle dofs by bind(); the operator block
    per angle (cached for the last angle), torque and band fields from nodal A."""

    def __init__(self, name, centre, r_inner, r_outer, speed_rpm=0.0, initial_angle=0.0, harmonics=0):
        centre = tuple(float(value) for value in centre)
        r_inner, r_outer = float(r_inner), float(r_outer)
        if not (len(centre) == 2 and all(math.isfinite(value) for value in centre)):
            raise ValueError(f"moving band '{name}': the centre must be two finite coordinates, got {centre}")
        if not (0.0 < r_inner < r_outer and math.isfinite(r_outer)):
            raise ValueError(f"moving band '{name}': needs 0 < inner_radius < outer_radius, got {r_inner}, {r_outer}")
        if not math.isfinite(float(speed_rpm)) or int(harmonics) < 0:
            raise ValueError(f"moving band '{name}': needs a finite speed and harmonics >= 0")
        self.name = name
        self.centre = centre
        self.r_inner, self.r_outer = r_inner, r_outer
        self.omega = 2.0 * math.pi * float(speed_rpm) / 60.0
        self.theta0 = math.radians(float(initial_angle))
        self.requested_harmonics = int(harmonics)
        self.torque = 0.0
        self.times, self.torques, self.angles = [], [], []
        self._cached = None

    def angle(self, time) -> float:
        """Rotor angle [rad] at `time` [s]."""
        return self.theta0 + self.omega * float(time)

    def polar(self, points) -> tuple:
        """(r, phi) of points (n, 2) about the centre."""
        dx, dy = points[:, 0] - self.centre[0], points[:, 1] - self.centre[1]
        return np.hypot(dx, dy), np.arctan2(dy, dx)

    def bind(self, inner_dofs, inner_points, outer_dofs, outer_points) -> None:
        """Circle dofs (rotor side inner, stator side outer) and their points (rotor points in the rotor frame at
        theta = 0, i.e. as meshed); the harmonics, projections and theta-independent blocks."""
        smaller = min(len(inner_dofs), len(outer_dofs))
        harmonics = self.requested_harmonics or smaller // 2
        if not 1 <= harmonics <= smaller // 2:
            raise ValueError(f"moving band '{self.name}': harmonics {harmonics} must lie in 1 .. {smaller // 2} (half "
                             'the nodes of the coarser circle; more would alias the P1 traces)')
        self.harmonics = harmonics
        self.inner_dofs = np.asarray(inner_dofs, dtype=np.int64)
        self.outer_dofs = np.asarray(outer_dofs, dtype=np.int64)
        self._inner_projection, self._inner_mean = trace_projection(self.polar(inner_points)[1], harmonics)
        self._outer_projection, self._outer_mean = trace_projection(self.polar(outer_points)[1], harmonics)
        nu0 = 1.0 / MU0
        n = np.arange(1, harmonics + 1, dtype=np.float64)
        self._ratio = self.r_outer / self.r_inner
        q = self._ratio ** -n
        self._q = q
        self._n = n
        self._diagonal = math.pi * nu0 * n * (1.0 + q * q) / (1.0 - q * q)
        self._coupling = -2.0 * math.pi * nu0 * n * q / (1.0 - q * q)
        self._mean_weight = 2.0 * math.pi * nu0 / math.log(self._ratio)
        Zr, Zs = self._inner_projection, self._outer_projection
        mr, ms = self._inner_mean, self._outer_mean
        self._inner_block = (np.real(Zr.T @ (self._diagonal[:, None] * np.conj(Zr)))
                             + self._mean_weight * np.outer(mr, mr))
        self._outer_block = (np.real(Zs.T @ (self._diagonal[:, None] * np.conj(Zs)))
                             + self._mean_weight * np.outer(ms, ms))
        self._cached = None

    def matrix(self, theta, n_dofs):
        """scipy CSR (n_dofs, n_dofs) of the band energy Hessian at rotor angle theta (cached for the last angle)."""
        if self._cached is not None and self._cached[0] == (theta, n_dofs):
            return self._cached[1]
        from scipy.sparse import coo_matrix   # lazy: scipy only inside functions
        turn = self._coupling * np.exp(-1j * self._n * theta)
        cross = (np.real(self._inner_projection.T @ (turn[:, None] * np.conj(self._outer_projection)))
                 - self._mean_weight * np.outer(self._inner_mean, self._outer_mean))
        dofs = np.concatenate((self.inner_dofs, self.outer_dofs))
        block = np.block([[self._inner_block, cross], [cross.T, self._outer_block]])
        rows = np.repeat(dofs, dofs.size)
        columns = np.tile(dofs, dofs.size)
        matrix = coo_matrix((block.ravel(), (rows, columns)), shape=(n_dofs, n_dofs)).tocsr()
        self._cached = ((theta, n_dofs), matrix)
        return matrix

    def _coefficients(self, values, theta) -> tuple:
        """(z1 turned into the stator frame, z2, u1, u2) of nodal A."""
        inner, outer = values[self.inner_dofs], values[self.outer_dofs]
        z1 = (self._inner_projection @ inner) * np.exp(-1j * self._n * theta)
        z2 = self._outer_projection @ outer
        return z1, z2, float(self._inner_mean @ inner), float(self._outer_mean @ outer)

    def torque_of(self, values, theta, thickness) -> float:
        """Torque on the rotor about +z [N m] for the out-of-plane length `thickness`."""
        z1, z2, _, _ = self._coefficients(values, theta)
        return -float(thickness) * float(np.sum(self._n * self._coupling * np.imag(z1 * np.conj(z2))))

    def flux_at(self, points, values, theta) -> tuple:
        """(B_x, B_y) [T] of the band solution at points (k, 2) inside the annulus (stator frame)."""
        z1, z2, u1, u2 = self._coefficients(values, theta)
        r, phi = self.polar(np.asarray(points, dtype=np.float64))
        x = (r / self.r_inner)[:, None]
        n, q = self._n[None, :], self._q[None, :]
        rising = (z2 - z1 * q) * (x / self._ratio) ** n / (1.0 - q * q)    # alpha x^n
        falling = (z1 - z2 * q) * x ** -n / (1.0 - q * q)                 # beta x^-n
        wave = np.exp(1j * n * phi[:, None])
        b_r = np.real(np.sum(1j * n * (rising + falling) * wave, axis=1)) / r
        b_phi = -((u2 - u1) / math.log(self._ratio) + np.real(np.sum(n * (rising - falling) * wave, axis=1))) / r
        cos, sin = np.cos(phi), np.sin(phi)
        return b_r * cos - b_phi * sin, b_r * sin + b_phi * cos

    def record(self, time, theta, torque) -> None:
        self.torque = torque
        self.times.append(float(time))
        self.angles.append(math.degrees(theta))
        self.torques.append(float(torque))

    def clear(self) -> None:
        self.torque = 0.0
        self.times.clear()
        self.torques.clear()
        self.angles.clear()
