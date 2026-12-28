"""wall_flow: what a steady flow of the film (vortices, persistent currents) adds to the joint waves of film and
vibrating wall: matrices for linear.LinearFilm.add_background_flow, on outlines, surfaces and planes. Host numpy."""
# Notation of wall_motion.py; v0 = grad phi0 the flow at rest, R = rho_s d, w = d(rho_s h)/dh, e = surface strain of u
# (with the motion along the normal). On material points of the wall the Lagrangian of the two fluids (the normal one
# moves with the wall) is, element area sqrt(g) dA, metric g_ab = delta_ab + 2 e_ab, R(h) = rho_s h,
#   int sqrt(g) { -rho h phi_t + R(h) [g^ab (u_t . d_b x) d_a phi - g^ab d_a phi d_b phi / 2] + .. } dA.
# The circulation around a loop of the wall is conserved, so phi0 does not depend on t there (a vortex is pinned to
# the wall). Of second order in (eta, u, phi) and first order in v0 there are
#   L1 = int { -(w eta v0 + F) . (grad phi - u_t) + R u_t . (v0 . grad) u } dA,   F[u] = R [(div_s u) v0 - 2 e . v0]:
# the flow is one against the MOVING wall, the wall stretches it, and the solid that carries it is a gyroscope. With
#   N = advection(w v0),   G_j(psi) = int F[U_j]* . grad psi dA,   E_j(chi) = int chi* w v0 . U_j dA,
#   H_ij = int U_i* . (F[U_j] + R (v0 . grad) U_j) dA,   W = H - H^H   (the rest of H is a time derivative in L1)
# the equations of linear.py "Moving wall" become (^H: adjoint)
#   rho M eta_t + B a_t = L phi + N^H eta + G^H a,   rho M phi_t - E a_t = -A eta - C a - N phi,
#   Ma v_t + B^T phi_t + E^H eta_t + W a_t = -C^T eta - Ka a - G phi.
# The rates stay on the left: the pencil remains Hermitian. E and W do no work, G does (modes.py).
# Checks: a body that moves as a whole along a line has G = 0, W = 0 and N (V . x) = E: a fast film (eta = 0) feels
# nothing. One that tilts has G = 0 and is a gyroscope, omega_+ - omega_- = L_z / I. A wall that slides in itself
# under a uniform film with rho_s = rho leaves the film in space alone: L (v0 . u) + G^H a = 0 and W = 0 (with u != 0
# at a vortex W is the force on it, W_ij = R kappa n (n . U_i x U_j) there, n quanta counted about the normal n).
# Left out: d / (radius of the wall) in these terms, (v0 / c3)^2.
#
# Surface, u real and Cartesian, J = grad_s u (J_cd = d_d u_c, tangent in d but not in c), v0 tangent (a normal part
# would count in E and W, not in G), at the quadrature points only (nothing of grad v0 enters):
#   F = R [(tr J) v0 - J . v0 - J^T . v0]   (G: grad psi leaves the tangent part of J . v0),
#   U_i . (F[U_j] + R (v0 . grad) U_j) = R U_i . [(tr J) v0 - J^T . v0 + n (n . J . v0)]:
# the wall that tilts along the flow stays. G, E and W are real, the pencil is complex.
# Quadrature. v0 ~ 1 / distance next to a vortex is summed with the points of the film's elements, wherever the vortex
# lies in its element; the core of 0.2 elements (vortices.py) bounds it. Against triangles that shrink to the vortex, 6
# to 13 elements per radius of a disk: W to 1.5e-3 for a wall that stretches in its plane (all force on the vortex),
# G, E and W together to 1e-4 of the splitting of a pair half film, half solid, 5e-4 of one 99.8 % solid. N, as on a
# solid at rest, to 1.2e-3 (7e-4 at 13 elements): the elements halved for the flow alone do not serve here.
#
# Outline of order m, u = (U_r, U_z, j U_phi) exp(-j m phi) (wall_motion.py), v0 = v e_phi, t the tangent,
# a = t . dU/ds, b = (U_r + m U_phi) / r, U_s = t . U:
#   F_phi = R v (a - b),   F_s = -j R v q,   q = dU_phi/ds - (m U_s + t_r U_phi) / r,
#   U_i* . (v0 . grad) U_j = -j (v / r) (m U_i . U_j + U_r,i U_phi,j + U_phi,i U_r,j):
# G, E and W are imaginary, the pencil is real.
from dataclasses import dataclass

import numpy as np

from .space import on_wall
from .wall_motion import surface_motion

TANGENT_TOLERANCE = 1e-6       # normal part of v0 against the largest speed in the element


@dataclass(frozen=True, eq=False)
class WallFlow:
    """The matrices of the module header for the k modes of a wall."""
    stretched: np.ndarray      # G (k, n_dofs)
    carried: np.ndarray        # E (n_dofs, k)
    turning: np.ndarray        # W (k, k), anti-Hermitian


def wall_flow(film, velocity, mobile_flux) -> WallFlow:
    """WallFlow of a LinearFilm with a MovingWall; velocity v0 [m/s], mobile_flux w v0 [kg/(m^2 s)]: (m, q, c)."""
    space, velocity, mobile_flux = on_wall(film.space, velocity, mobile_flux)
    shapes, count = film.wall.shapes, film.wall.count
    if space.kind == 'outline':
        terms, phase = _outline_terms, 1j
        if np.any(velocity[..., 0]):
            raise ValueError(f'{film.name}: on a vibrating solid only a flow around the axis of a round body is known')
    elif space.kind == 'surface':
        terms, phase = _surface_terms, 1.0
        across = np.abs(np.einsum('mqc,mqc->mq', velocity, space.normals)).max(axis=1)
        if (across > TANGENT_TOLERANCE * np.linalg.norm(velocity, axis=-1).max(axis=1)).any():
            raise ValueError(f'{film.name}: the background flow leaves the surface: its velocity must be tangent to '
                             'the film elements')
    else:
        raise ValueError(f'{film.name}: a flow over a vibrating solid is not known on a film along a line')
    mass = film.superfluid_density * film.thickness                                         # R
    stretched, carried = np.empty((count, space.n_dofs)), np.empty((space.n_dofs, count))
    moved, pushed = [], []               # U_i and weighted Y_j: their product is int U_i . Y_j dA = phase H_ij
    for k in range(count):
        along, around, crossed, motion, push = terms(space, shapes[:, :, k], mass, velocity, mobile_flux)
        stretched[k] = space.gradient_load(along) - space.load(around)
        carried[:, k] = space.load(crossed)
        moved.append(motion)
        pushed.append(push)
    moved, pushed = (np.reshape(entries, (count, -1)) for entries in (moved, pushed))
    work = np.conj(phase) * (moved @ pushed.T)
    return WallFlow(phase * stretched, phase * carried, work - work.conj().T)


def _outline_terms(space, shape, mass, velocity, mobile_flux) -> tuple:
    """(vector and number whose gradient_load - load is G / j, w v0 . U / j, U and weights x Y (components, m, q)) of
    one shape (n_dofs, 3)."""
    m, radius, flow = space.azimuthal_order, space.radius, mass * velocity[..., 1]          # R v
    tangent_r, tangent_z = -space.normals[..., 1], space.normals[..., 0]                    # n = (t_z, -t_r)
    u_r, u_z, u_phi = (space.values_at_quadrature(shape[:, c]) for c in range(3))
    slope_r, slope_z, slope_phi = (space.gradients_at_quadrature(shape[:, c])[..., 0].real for c in range(3))
    shear = slope_phi - (m * (tangent_r * u_r + tangent_z * u_z) + tangent_r * u_phi) / radius                      # q
    stretch = tangent_r * slope_r + tangent_z * slope_z - (u_r + m * u_phi) / radius         # a - b
    return (np.stack([flow * shear, np.zeros_like(flow)], axis=-1), flow * m / radius * stretch,
            mobile_flux[..., 1] * u_phi, np.stack([u_r, u_z, u_phi]), space.weights * flow * np.stack([
                tangent_r * shear + (m * u_r + u_phi) / radius, tangent_z * shear + m * u_z / radius,
                stretch + (m * u_phi + u_r) / radius]))


def _surface_terms(space, shape, mass, velocity, mobile_flux) -> tuple:
    """_outline_terms on faces in 3D, Cartesian and without the factor j; U at the dofs, Y as its loads (3, n_dofs)."""
    along, crossed, _, push = surface_densities(space, shape, mass, velocity, mobile_flux)
    return along, 0.0, crossed, shape.T, np.stack([space.load(push[..., c]) for c in range(3)])


def surface_densities(space, shape, mass, velocity, mobile_flux) -> tuple:
    """(F without what G drops, w v0 . U, U and Y (m, q, 3)) of one shape at the quadrature points of faces in 3D."""
    values, slopes = surface_motion(space, shape)
    forward = np.einsum('mqcd,mqd->mqc', slopes, velocity)                                   # J . v0
    common = (np.trace(slopes, axis1=-2, axis2=-1)[..., None] * velocity
              - np.einsum('mqcd,mqc->mqd', slopes, velocity))                                # (tr J) v0 - J^T . v0
    tilted = np.einsum('mqc,mqc->mq', forward, space.normals)[..., None] * space.normals
    return (mass[..., None] * (common - forward), np.einsum('mqc,mqc->mq', mobile_flux, values), values,
            mass[..., None] * (common + tilted))


class WallWaves:
    """What the moving wall adds to the coupling of two joint waves by a flow v0, as a vector that multiplies v0
    (vortex_signal.SplittingResponse). film: LinearFilm on a plane with a MovingWall, mobile: w (m, q). With P and T of
    vortices.py "Splitting" and waves a, b of frequencies omega_a, omega_b
      j H_ab = -(P - T omega)_ab + (P - T omega)_ba = -int v0 . c dA;
    c without the part of the film alone, w (eta_a grad phi_b - eta_b grad phi_a), is `density`."""

    def __init__(self, film, mobile):
        if film.space.kind != 'planar':
            raise ValueError(f'{film.name}: the coupling of joint waves place by place is known on a plane only')
        self.space, self.shapes, self.mobile = on_wall(film.space)[0], film.wall.shapes, mobile[..., None]
        self.mass = (film.superfluid_density * film.thickness)[..., None]                                       # R

    def density(self, first, second) -> np.ndarray:
        """(m, q, 2) of two waves, each (a (k,), omega a (k,), eta (m, q), grad phi^ (m, q, 2)); real."""
        motions = [[surface_motion(self.space, self.shapes @ part) for part in wave[:2]] for wave in (first, second)]
        ((moved_a, rate_a), (moved_b, rate_b)), (eta_a, slope_a), (eta_b, slope_b) = motions, first[2:], second[2:]
        turning = (self._pushed(moved_a, rate_b) - self._pushed(rate_b, moved_a)
                   + self._pushed(rate_a, moved_b) - self._pushed(moved_b, rate_a))                  # W of T omega
        return (self.mass * (self._stretched(moved_a, slope_b) - self._stretched(moved_b, slope_a) + 0.5 * turning)
                - self.mobile * (eta_a[..., None] * rate_b[0][..., :2] - eta_b[..., None] * rate_a[0][..., :2]))

    @staticmethod
    def _stretched(motion, slope) -> np.ndarray:
        """F[U] . grad psi / R as a vector on v0."""
        plane = motion[1][..., :2, :2]                                                                           # J
        return (np.trace(plane, axis1=-2, axis2=-1)[..., None] * slope - np.einsum('mqdc,mqd->mqc', plane, slope)
                - np.einsum('mqcd,mqd->mqc', plane, slope))

    @staticmethod
    def _pushed(first, second) -> np.ndarray:
        """U_i . (F[U_j] + R (v0 . grad) U_j) / R as a vector on v0."""
        moved, slopes = first[0], second[1]
        plane, along = slopes[..., :2, :2], moved[..., :2]
        return (np.trace(plane, axis1=-2, axis2=-1)[..., None] * along - np.einsum('mqcd,mqd->mqc', plane, along)
                + moved[..., 2:] * slopes[..., 2, :2])
