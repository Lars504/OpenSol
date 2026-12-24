"""Rigid round obstacles of the 3D contact (contact3d.RigidPlaneContact3D): sphere and cylinder with the solid outside,
socket (inside a sphere) and bore (inside a cylinder), an endless cylinder about an axis; their gap and the tangential
slip on the curved surface as a potential's variable, so that the friction tangent stays exact and symmetric."""
# Point y relative to the (moving) centre, for a cylinder a point of its axis; d = y without its part along the axis a,
# rho = |d|, n = d / rho, T = (I [- a a^T]) - n n^T. Gap g = sigma (rho - R), sigma = +1 outside / -1 inside, grad g =
# sigma n, H_g = sigma T / rho.
# Friction: the traction is the gradient of the return map's potential of a slip vector w(y) that vanishes at the
# committed state, force J^T q with J = dw / dy, tangent eps_T J^T D J - d2(q . w) / dy2 (D: coulomb_return_3d).
# Cylinder: the surface unrolls, w = (R (theta - theta_n) wrapped to +-pi R, z - z_n, 0) in the committed chart, J rows R
# tau / rho and a with tau = a x n, d2(q . w) = -q_0 R (n tau^T + tau n^T) / rho^2.
# Sphere: w = the logarithmic map at the committed direction m: the vector of the tangent plane at m along the great
# circle to n, as long as its arc, w = R f(c) (n - c m), c = n . m, f(c) = theta / sin theta, theta = arccos c. With q . m
# = 0: q . w = R f(c) (q . n), whose derivatives need f', f'' (closed forms; their series near c = 1, where they
# cancel). Along the arc the traction is exactly |q| R / rho; across it q is stretched by theta / sin theta (1 +
# theta^2 / 6 of one increment's angle). accept carries lambda_T along the arc to the new tangent plane (parallel
# transport: its size stays). A loaded point beyond a quarter turn in one increment raises ContactSearchStale (step cut).
import math

import numpy as np

from .contact import ContactSearchStale

ROUND_SHAPES = {'sphere': (1.0, False), 'socket': (-1.0, False),   # shape: (sigma, has an axis)
                'cylinder': (1.0, True), 'bore': (-1.0, True)}
CONTACT_SHAPES_3D = ('plane', *ROUND_SHAPES)
_IDENTITY = np.eye(3)
_SERIES_RANGE, _SERIES_TERMS = 0.05, 14   # 1 - c below which f is summed; term ratio (1 - c) / 2


def _outer(first, second) -> np.ndarray:
    return first[..., :, None] * second[..., None, :]


class RadialFrame:
    """rho (...), normal n (..., 3) and T (tangent projector, on request) of points `relative` (..., 3) to the centre."""

    def __init__(self, relative, radius, axis=None):
        self.axis = axis
        across = relative if axis is None else relative - (relative @ axis)[..., None] * axis
        self.rho = np.maximum(np.linalg.norm(across, axis=-1), 1e-12 * radius)   # a point at the centre: no NaN
        self.normal = across / self.rho[..., None]

    def tangent_projector(self) -> np.ndarray:
        span = _IDENTITY if self.axis is None else _IDENTITY - np.outer(self.axis, self.axis)
        return span - _outer(self.normal, self.normal)


def arc_ratio(cosine) -> tuple:
    """f = theta / sin theta and its first two derivatives by c = cos theta (c > -1)."""
    c = np.clip(np.asarray(cosine, dtype=np.float64), -1.0 + 1e-6, 1.0)
    u = 1.0 - c
    near = u < _SERIES_RANGE
    # f = sum_n a_n u^n, a_0 = 1, a_n = a_(n-1) n / (2 n + 1)
    value, slope, curvature = np.zeros_like(c), np.zeros_like(c), np.zeros_like(c)
    coefficients = [1.0]
    for n in range(1, _SERIES_TERMS):
        coefficients.append(coefficients[-1] * n / (2.0 * n + 1.0))
    small = np.where(near, u, 0.0)
    for n in range(_SERIES_TERMS - 1, -1, -1):   # Horner with derivatives by u
        curvature = curvature * small + 2.0 * slope
        slope = slope * small + value
        value = value * small + coefficients[n]
    sine2 = np.where(near, 1.0, 1.0 - c * c)
    closed = np.arccos(np.where(near, 0.0, c)) / np.sqrt(sine2)
    closed_slope = (c * closed - 1.0) / sine2
    closed_curvature = (closed + 3.0 * c * closed_slope) / sine2
    return (np.where(near, value, closed), np.where(near, -slope, closed_slope),
            np.where(near, curvature, closed_curvature))


class SphereSlip:
    """Slip of points on a sphere since the committed directions m (..., 3) (module header); `measure` n is the next
    committed value."""

    def __init__(self, relative, committed, radius, axis=None):
        self.radius, self.base = radius, committed
        self.frame = RadialFrame(relative, radius)
        self.measure = self.frame.normal
        self.cosine = np.einsum('...a,...a->...', self.measure, committed)
        self.ratio, self.slope, self.curvature = arc_ratio(self.cosine)

    @staticmethod
    def start(relative, radius, axis) -> np.ndarray:
        return RadialFrame(relative, radius).normal

    def slip(self) -> np.ndarray:
        return (self.radius * self.ratio)[..., None] * (self.measure - self.cosine[..., None] * self.base)

    def check(self, loaded, name) -> None:
        """ContactSearchStale when a loaded point went beyond a quarter turn."""
        if np.any(loaded & (self.cosine < 0.0)):
            raise ContactSearchStale(f"contact '{name}': a pressed point slid more than a quarter turn round the sphere "
                                     'in one increment')

    def _gradient(self, vector) -> np.ndarray:
        """Gradient of vector . n: T vector / rho."""
        normal = self.measure
        along = np.einsum('...a,...a->...', vector, normal)[..., None]
        return (vector - along * normal) / self.frame.rho[..., None]

    def _hessian(self, vector) -> np.ndarray:
        """Second derivative of vector . n: -(n (T v)^T + (T v) n^T + (v . n) T) / rho^2."""
        normal, rho = self.measure, self.frame.rho
        along = np.einsum('...a,...a->...', vector, normal)
        mixed = _outer(normal, vector - along[..., None] * normal)
        return -(mixed + np.swapaxes(mixed, -1, -2)
                 + along[..., None, None] * self.frame.tangent_projector()) / (rho * rho)[..., None, None]

    def pull(self, traction) -> np.ndarray:
        """J^T q: the traction on the solid of the slip force q (tangent plane at m)."""
        turned = np.einsum('...a,...a->...', traction, self.measure)
        return self.radius * ((self.slope * turned)[..., None] * self._gradient(self.base)
                              + self.ratio[..., None] * self._gradient(traction))

    def jacobian(self) -> np.ndarray:
        normal, base = self.measure, self.base
        by_cosine = self.slope[..., None] * (normal - self.cosine[..., None] * base) - self.ratio[..., None] * base
        turn = self.frame.tangent_projector() / self.frame.rho[..., None, None]
        return self.radius * (_outer(by_cosine, self._gradient(base)) + self.ratio[..., None, None] * turn)

    def hessian(self, traction) -> np.ndarray:
        """d2(q . w) / dy2 at fixed q."""
        turned = np.einsum('...a,...a->...', traction, self.measure)
        by_base, by_traction = self._gradient(self.base), self._gradient(traction)
        mixed = _outer(by_base, by_traction)
        return self.radius * ((self.curvature * turned)[..., None, None] * _outer(by_base, by_base)
                              + self.slope[..., None, None] * (mixed + np.swapaxes(mixed, -1, -2))
                              + (self.slope * turned)[..., None, None] * self._hessian(self.base)
                              + self.ratio[..., None, None] * self._hessian(traction))

    @staticmethod
    def carry(traction, committed, measure) -> np.ndarray:
        """q parallel-transported along the arc from the committed direction to the new one."""
        turned = np.einsum('...a,...a->...', traction, measure)
        cosine = np.einsum('...a,...a->...', committed, measure)
        return traction - (turned / np.maximum(1.0 + cosine, 1e-6))[..., None] * (committed + measure)


class CylinderSlip:
    """Slip of points on an endless cylinder since the committed chart values (R theta, z, 0) (module header);
    `measure` is the next committed value."""

    def __init__(self, relative, committed, radius, axis):
        self.radius, self.axis = radius, axis
        self.frame = RadialFrame(relative, radius, axis)
        self.measure = self.start(relative, radius, axis)
        self.base = committed
        self.around = np.cross(axis, self.frame.normal)   # tau

    @staticmethod
    def start(relative, radius, axis) -> np.ndarray:
        first = np.cross(axis, _IDENTITY[int(np.argmin(np.abs(axis)))])
        first = first / np.linalg.norm(first)
        angle = np.arctan2(relative @ np.cross(axis, first), relative @ first)
        return np.stack([radius * angle, relative @ axis, np.zeros_like(angle)], axis=-1)

    def slip(self) -> np.ndarray:
        slip = self.measure - self.base
        period = 2.0 * math.pi * self.radius
        slip[..., 0] = np.mod(slip[..., 0] + 0.5 * period, period) - 0.5 * period   # the branch cut of theta
        return slip

    def check(self, loaded, name) -> None:
        """The chart is exact at any angle."""

    def pull(self, traction) -> np.ndarray:
        return ((traction[..., 0] * self.radius / self.frame.rho)[..., None] * self.around
                + traction[..., 1, None] * self.axis)

    def jacobian(self) -> np.ndarray:
        rows = np.zeros(self.around.shape[:-1] + (3, 3))
        rows[..., 0, :] = (self.radius / self.frame.rho)[..., None] * self.around
        rows[..., 1, :] = self.axis
        return rows

    def hessian(self, traction) -> np.ndarray:
        mixed = _outer(self.frame.normal, self.around)
        scale = -traction[..., 0] * self.radius / (self.frame.rho * self.frame.rho)
        return scale[..., None, None] * (mixed + np.swapaxes(mixed, -1, -2))

    @staticmethod
    def carry(traction, committed, measure) -> np.ndarray:
        return np.array(traction)


def slip_class(shape):
    """The slip measure of a round shape."""
    return CylinderSlip if ROUND_SHAPES[shape][1] else SphereSlip
