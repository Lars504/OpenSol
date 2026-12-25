"""wall_flow: what a steady flow of the film (vortices, persistent currents) adds to the joint waves of film and
vibrating wall: matrices for linear.LinearFilm.add_background_flow, on outlines. Host numpy."""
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
# at a vortex W is the force on it).
# Left out: d / (radius of the wall) in these terms, (v0 / c3)^2.
#
# Outline of order m, u = (U_r, U_z, j U_phi) exp(-j m phi) (wall_motion.py), v0 = v e_phi, t the tangent,
# a = t . dU/ds, b = (U_r + m U_phi) / r, U_s = t . U:
#   F_phi = R v (a - b),   F_s = -j R v q,   q = dU_phi/ds - (m U_s + t_r U_phi) / r,
#   U_i* . (v0 . grad) U_j = -j (v / r) (m U_i . U_j + U_r,i U_phi,j + U_phi,i U_r,j):
# G, E and W are imaginary, the pencil is real.
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class WallFlow:
    """The matrices of the module header for the k modes of a wall."""
    stretched: np.ndarray      # G (k, n_dofs)
    carried: np.ndarray        # E (n_dofs, k)
    turning: np.ndarray        # W (k, k), anti-Hermitian


def wall_flow(film, velocity, mobile_flux) -> WallFlow:
    """WallFlow of a LinearFilm with a MovingWall; velocity v0 [m/s], mobile_flux w v0 [kg/(m^2 s)]: (m, q, 2)."""
    space, shapes, count = film.space, film.wall.shapes, film.wall.count
    if space.kind != 'outline' or np.any(velocity[..., 0]):
        raise ValueError(f'{film.name}: on a vibrating solid only a flow around the axis of a round body is known')
    m, radius = space.azimuthal_order, space.radius
    tangent_r, tangent_z = -space.normals[..., 1], space.normals[..., 0]                    # n = (t_z, -t_r)
    flow = film.superfluid_density * film.thickness * velocity[..., 1]                      # R v
    stretched, carried = np.empty((count, space.n_dofs)), np.empty((space.n_dofs, count))
    moved, pushed = [], []               # U and Y_j with j H_ij = int U_i . Y_j dA, components (r, z, phi)
    for k in range(count):
        u_r, u_z, u_phi = (space.values_at_quadrature(shapes[:, c, k]) for c in range(3))
        slope_r, slope_z, slope_phi = (space.gradients_at_quadrature(shapes[:, c, k])[..., 0].real for c in range(3))
        shear = slope_phi - (m * (tangent_r * u_r + tangent_z * u_z) + tangent_r * u_phi) / radius                  # q
        stretch = tangent_r * slope_r + tangent_z * slope_z - (u_r + m * u_phi) / radius     # a - b
        stretched[k] = (space.gradient_load(np.stack([flow * shear, np.zeros_like(flow)], axis=-1))
                        - space.load(flow * m / radius * stretch))
        carried[:, k] = space.load(mobile_flux[..., 1] * u_phi)
        moved.append(np.stack([u_r, u_z, u_phi]))
        pushed.append(space.weights * flow * np.stack([
            tangent_r * shear + (m * u_r + u_phi) / radius, tangent_z * shear + m * u_z / radius,
            stretch + (m * u_phi + u_r) / radius]))
    moved, pushed = (np.reshape(entries, (count, -1)) for entries in (moved, pushed))
    work = moved @ pushed.T
    return WallFlow(1j * stretched, 1j * carried, -1j * (work + work.T))
