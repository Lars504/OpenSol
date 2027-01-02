"""D3Q19 lattice-Boltzmann kernels of FluidPhysics3D (fluid_flow_3d): TRT collision (magic parameter 3/16), He-Luo
incompressible equilibrium on shifted populations g = f - w, Guo forcing, pull streaming with the face rules fused in;
every kernel a core.kernels twin (numpy twin of the same call on the cpu backend; no numba twin), a RawKernel per real
type (real_t sources with float literals: core.kernels.real_source). The step compiles per
local-relaxation model: turbulence closures (Smagorinsky, mixing length) or generalized Newtonian viscosities; and per
porous media (POROUS: the Guo-Zhao generalized model with per-cell porosity, diagonal (anisotropic) Darcy and
Forchheimer drag) and a two-phase
field with a density ratio (MULTIPHASE: velocity-based phase-field LBM, phase_field3d supplies the phase derivatives);
and per wall model of interior solids (BOUZIDI: linear interpolated bounce-back at the wall fractions of
bouzidi.wall_links_3d, else halfway). lbm3d_wall_force: the momentum-exchange force on interior solids."""
import weakref
from typing import NamedTuple

import numpy as np

from ...core.backend import cp
from ...core.kernels import real_raw_twin, twin
from .lattice import (FACE_PERIODIC, FACE_PRESSURE, FACE_SLIP, FACE_VELOCITY, FACE_WALL, REAL_BITS_SOURCE)

N_DIRECTIONS_3D = 19
# D3Q19 directions (i along x, j along y, k along z): rest, the 6 axis links, the 12 edge diagonals; the opposite of an
# odd q is q + 1 (pairs (1, 2), (3, 4), ..., (17, 18))
DIRECTIONS_3D = np.array([(0, 0, 0),
                          (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
                          (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0),
                          (1, 0, 1), (-1, 0, -1), (1, 0, -1), (-1, 0, 1),
                          (0, 1, 1), (0, -1, -1), (0, 1, -1), (0, -1, 1)], dtype=np.int64)
WEIGHTS_3D = np.array([1.0 / 3.0] + [1.0 / 18.0] * 6 + [1.0 / 36.0] * 12)
OPPOSITE_3D = tuple(0 if q == 0 else (q + 1 if q % 2 else q - 1) for q in range(N_DIRECTIONS_3D))
_INDEX_OF = {tuple(int(value) for value in direction): q for q, direction in enumerate(DIRECTIONS_3D)}
# MIRROR_3D[axis][q]: the direction q reflected across a plane normal to axis (its axis component negated)
MIRROR_3D = tuple(tuple(_INDEX_OF[tuple(-value if a == axis else value for a, value in enumerate(direction))]
                        for direction in (tuple(int(v) for v in row) for row in DIRECTIONS_3D))
                  for axis in range(3))
N_FACE_VALUES = 4   # per face position: lattice u_x, u_y, u_z (wall / velocity faces), density deviation (pressure)
# A link leaving the window across two faces (an edge cell, diagonal link) takes the rule of the face of lowest rank
# (ties: the lower axis): walls first, then velocity, pressure, slip (two slip faces: the double mirror = bounce-back).
FACE_RANK = {FACE_WALL: 0, FACE_VELOCITY: 1, FACE_PRESSURE: 2, FACE_SLIP: 3, FACE_PERIODIC: 99}
_FACE_RANK_TABLE = tuple(FACE_RANK[kind] for kind in range(5))
VELOCITY_CHECK_BLOCKS_3D = 64
N_POROUS_VALUES = 5         # porous argument per cell: lattice drag D_x, D_y, D_z, Forchheimer E, porosity eps
POROUS_NEWTON_PASSES = 4    # Newton passes on |u| of an anisotropic Forchheimer drag (exact at once when isotropic)
_ZERO = np.float32(0.0)
_AXES = (0, 1, 2)


def _c_table(declaration, values):
    return f"__constant__ {declaration} = {{{', '.join(str(value) for value in values)}}};"


_TABLES = '\n'.join((
    _c_table('int LINK_X[19]', DIRECTIONS_3D[:, 0]),
    _c_table('int LINK_Y[19]', DIRECTIONS_3D[:, 1]),
    _c_table('int LINK_Z[19]', DIRECTIONS_3D[:, 2]),
    _c_table('int LINK_OPPOSITE[19]', OPPOSITE_3D),
    _c_table('int LINK_MIRROR[57]', [q for axis in range(3) for q in MIRROR_3D[axis]]),
    _c_table('real_t LINK_WEIGHT[19]', [f'1.f / {round(1.0 / value)}.f' for value in WEIGHTS_3D]),
    _c_table('int FACE_RANK[5]', _FACE_RANK_TABLE),
))

# One lattice step per launch (one thread per window cell, n = (i wy + j) wz + k): gather the post-collision
# populations g* of the previous step (pull), halfway bounce-back off solid neighbours, the face rules for links from
# outside the window, then collide (TRT) and write g*, the lattice velocity u = sum c g + a / 2 (rho0 = 1) into the
# other velocity buffer and the density deviation rho - 1. Face rules (face values (face, component, position):
# components u_x, u_y, u_z of a wall / velocity face, 3 = density deviation of a pressure face; position j wz + k on x
# faces, i wz + k on y faces, i wy + j on z faces):
# - wall, velocity: moving bounce-back g*_qbar + 6 w_q c_q . u_b (He-Luo, rho0 = 1);
# - slip: specular, the mirrored population of the ghost's mirror image (the upstream cell along the face; bounce-back
#   where that image is solid, and at an edge between two slip faces: the double mirror);
# - pressure: anti-bounce-back -g*_qbar + 2 w_q (rho_b - 1 + 4.5 (c.u)^2 - 1.5 u^2) - 6 (1/omega+ - 1/2) w_q c c : grad u
#   with u and grad u of the previous step (the other velocity buffer: race free) at the link midpoint (the average
#   of the gradients of the cell and of its neighbour along the link's tangential part, when that one is fluid).
# BOUZIDI 1 (solver_defaults.conformal_boundaries): a solid-source link of a cell with wall_row >= 0 takes the linear
# interpolated bounce-back at the wall fraction delta of that link (bouzidi.wall_links_3d, 18 per row): delta >= 1/2
# mixes g*_qbar and g*_q of the cell, delta < 1/2 g*_qbar of the cell and of its upstream fluid cell n + c_q (halfway
# without one in the window); the weights sum to 1, so the shifted populations need no correction. Outer faces keep
# their face rules. The Bouzidi link runs out of line (__noinline__) so its dynamic indexing never spills a bulk cell.
# Same arithmetic as the numpy twin _step_host (a change here changes it in one edit).
_WALL_LINK_SOURCE = r'''
__device__ __forceinline__ int wrap_once(const int index, const int size)
{
    return index < 0 ? index + size : (index >= size ? index - size : index);
}

// population q pulled across the solid link n -> n - c_q with the wall at delta of the link (delta = 1/2: halfway,
// exactly the bounce g*_qbar(n))
__device__ __noinline__ real_t bouzidi_value(const real_t* __restrict__ g_in, const bool* __restrict__ fluid,
                                            const real_t delta, const int q, const int i, const int j, const int k,
                                            const int n, const int wx, const int wy, const int wz,
                                            const bool periodic_x, const bool periodic_y, const bool periodic_z,
                                            const real_t bounce)
{
    const int n_cells = wx * wy * wz;
    if (delta >= 0.5f) return (0.5f / delta) * bounce + (1.f - 0.5f / delta) * g_in[q * n_cells + n];
    int ui = i + LINK_X[q], uj = j + LINK_Y[q], uk = k + LINK_Z[q];
    if (periodic_x) ui = wrap_once(ui, wx);
    if (periodic_y) uj = wrap_once(uj, wy);
    if (periodic_z) uk = wrap_once(uk, wz);
    if (ui >= 0 && ui < wx && uj >= 0 && uj < wy && uk >= 0 && uk < wz) {
        const int u = (ui * wy + uj) * wz + uk;
        if (fluid[u]) return 2.f * delta * bounce + (1.f - 2.f * delta) * g_in[LINK_OPPOSITE[q] * n_cells + u];
    }
    return bounce;
}
'''

_STEP_SOURCE = r'''
@TABLES@

__device__ __forceinline__ int wrap_index(int index, const int size)
{
    index %= size;
    return index < 0 ? index + size : index;
}

// previous-step lattice velocity of window cell (i, j, k): periodic axes wrap, a cell beyond a slip face reads its
// mirror image (the component normal to that face negated); false outside the window or solid
__device__ bool neighbour_velocity(const real_t* vel, const bool* fluid, const int* face_kind, const int i,
                                   const int j, const int k, const int wx, const int wy, const int wz,
                                   const bool* periodic, real_t* u)
{
    int cell[3] = {i, j, k};
    const int size[3] = {wx, wy, wz};
    real_t sign[3] = {1.f, 1.f, 1.f};
    for (int a = 0; a < 3; ++a) {
        if (periodic[a]) {
            cell[a] = wrap_index(cell[a], size[a]);
        } else if (cell[a] < 0 && face_kind[2 * a] == 1) {
            cell[a] = -1 - cell[a]; sign[a] = -1.f;
        } else if (cell[a] >= size[a] && face_kind[2 * a + 1] == 1) {
            cell[a] = 2 * size[a] - 1 - cell[a]; sign[a] = -1.f;
        }
        if (cell[a] < 0 || cell[a] >= size[a]) return false;
    }
    const int s = (cell[0] * wy + cell[1]) * wz + cell[2];
    if (!fluid[s]) return false;
    const int n_cells = wx * wy * wz;
    for (int a = 0; a < 3; ++a) u[a] = sign[a] * vel[a * n_cells + s];
    return true;
}

__device__ bool offset_velocity(const real_t* vel, const bool* fluid, const int* face_kind, const int i, const int j,
                                const int k, const int axis, const int offset, const int wx, const int wy,
                                const int wz, const bool* periodic, real_t* u)
{
    return neighbour_velocity(vel, fluid, face_kind, i + (axis == 0 ? offset : 0), j + (axis == 1 ? offset : 0),
                              k + (axis == 2 ? offset : 0), wx, wy, wz, periodic, u);
}

// previous-step velocity gradient G[a * 3 + b] = d_a u_b at fluid cell (i, j, k) of a face normal to `axis` (inward
// +1 / -1): tangential derivatives central, else one-sided second order (two fluid cells on one side), else first
// order, else 0; the normal derivative one-sided inward (0 without a fluid inward neighbour), d_n u_n from
// continuity -(d_t1 u_t1 + d_t2 u_t2)
__device__ void face_gradient(const real_t* vel, const bool* fluid, const int* face_kind, const int axis,
                              const int inward, const int i, const int j, const int k, const int wx, const int wy,
                              const int wz, const bool* periodic, real_t* G)
{
    const int n_cells = wx * wy * wz;
    const int s0 = (i * wy + j) * wz + k;
    real_t u0[3], up[3], um[3], u2[3];
    for (int b = 0; b < 3; ++b) u0[b] = vel[b * n_cells + s0];
    for (int a = 0; a < 3; ++a) {
        if (a == axis) continue;
        const bool has_plus = offset_velocity(vel, fluid, face_kind, i, j, k, a, 1, wx, wy, wz, periodic, up);
        const bool has_minus = offset_velocity(vel, fluid, face_kind, i, j, k, a, -1, wx, wy, wz, periodic, um);
        if (has_plus && has_minus) {
            for (int b = 0; b < 3; ++b) G[3 * a + b] = 0.5f * (up[b] - um[b]);
        } else if (has_plus) {
            if (offset_velocity(vel, fluid, face_kind, i, j, k, a, 2, wx, wy, wz, periodic, u2)) {
                for (int b = 0; b < 3; ++b) G[3 * a + b] = 0.5f * (-3.f * u0[b] + 4.f * up[b] - u2[b]);
            } else {
                for (int b = 0; b < 3; ++b) G[3 * a + b] = up[b] - u0[b];
            }
        } else if (has_minus) {
            if (offset_velocity(vel, fluid, face_kind, i, j, k, a, -2, wx, wy, wz, periodic, u2)) {
                for (int b = 0; b < 3; ++b) G[3 * a + b] = 0.5f * (3.f * u0[b] - 4.f * um[b] + u2[b]);
            } else {
                for (int b = 0; b < 3; ++b) G[3 * a + b] = u0[b] - um[b];
            }
        } else {
            for (int b = 0; b < 3; ++b) G[3 * a + b] = 0.f;
        }
    }
    if (offset_velocity(vel, fluid, face_kind, i, j, k, axis, inward, wx, wy, wz, periodic, up)) {
        for (int b = 0; b < 3; ++b) G[3 * axis + b] = inward * (up[b] - u0[b]);
    } else {
        for (int b = 0; b < 3; ++b) G[3 * axis + b] = 0.f;
    }
    const int t1 = axis == 0 ? 1 : 0;
    const int t2 = axis == 2 ? 1 : 2;
    G[4 * axis] = -(G[4 * t1] + G[4 * t2]);
}

// g*_q of fluid cell n = (i, j, k) whose source cell (si, sj, sk) (wrapped on periodic axes) lies outside the window
__device__ __noinline__ real_t face_link(const real_t* __restrict__ g_in, const real_t* __restrict__ vel,
                                        const bool* __restrict__ fluid, const int* __restrict__ face_kind,
                                        const real_t* __restrict__ face_values, const real_t wp, const int q,
                                        const int i, const int j, const int k, const int si, const int sj,
                                        const int sk, const int n, const int wx, const int wy, const int wz,
                                        const int face_length, const bool* periodic)
{
    const int n_cells = wx * wy * wz;
    const int size[3] = {wx, wy, wz};
    const int source[3] = {si, sj, sk};
    const int cell[3] = {i, j, k};
    int face = 0, best = 1000, crossed = 0;
    for (int a = 0; a < 3; ++a) {
        if (source[a] >= 0 && source[a] < size[a]) continue;
        ++crossed;
        const int candidate = 2 * a + (source[a] < 0 ? 0 : 1);
        const int rank = FACE_RANK[face_kind[candidate]];
        if (rank < best) { best = rank; face = candidate; }
    }
    const int axis = face / 2;
    const int kind = face_kind[face];
    const real_t bounce = g_in[LINK_OPPOSITE[q] * n_cells + n];
    const int link[3] = {LINK_X[q], LINK_Y[q], LINK_Z[q]};
    if (kind == 1) {   // slip
        if (crossed > 1) return bounce;
        int m[3] = {si, sj, sk};
        m[axis] = cell[axis];
        const int s = (m[0] * wy + m[1]) * wz + m[2];
        return fluid[s] ? g_in[LINK_MIRROR[axis * 19 + q] * n_cells + s] : bounce;
    }
    const int position = axis == 0 ? j * wz + k : (axis == 1 ? i * wz + k : i * wy + j);
    const real_t* values = face_values + face * 4 * face_length;
    const real_t weight = LINK_WEIGHT[q];
    if (kind == 3) {   // pressure
        real_t G[9], side_gradient[9];
        const int inward = (face % 2 == 0) ? 1 : -1;
        face_gradient(vel, fluid, face_kind, axis, inward, i, j, k, wx, wy, wz, periodic, G);
        for (int t = 0; t < 3; ++t) {
            if (t == axis || link[t] == 0) continue;
            int side[3] = {i, j, k};
            side[t] -= link[t];
            if (periodic[t]) side[t] = wrap_index(side[t], size[t]);
            if (side[t] >= 0 && side[t] < size[t] && fluid[(side[0] * wy + side[1]) * wz + side[2]]) {
                face_gradient(vel, fluid, face_kind, axis, inward, side[0], side[1], side[2], wx, wy, wz, periodic,
                              side_gradient);
                for (int m = 0; m < 9; ++m) G[m] = 0.5f * (G[m] + side_gradient[m]);
            }
        }
        const real_t ux = vel[n], uy = vel[n_cells + n], uz = vel[2 * n_cells + n];
        const real_t cu = link[0] * ux + link[1] * uy + link[2] * uz;
        real_t shear = 0.f;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) shear += (real_t)(link[a] * link[b]) * G[3 * a + b];
        return -bounce + 2.f * weight * (values[3 * face_length + position] + 4.5f * cu * cu
                                         - 1.5f * (ux * ux + uy * uy + uz * uz))
               - 6.f * (1.f / wp - 0.5f) * weight * shear;
    }
    // wall / velocity
    const real_t cu = link[0] * values[position] + link[1] * values[face_length + position]
                     + link[2] * values[2 * face_length + position];
    return bounce + 6.f * weight * cu;
}

// non-equilibrium second moment with the Guo correction: Pi = sum c c g - dev/3 I - (u u - (a u + u a) / 2) / eps =
// -2 tau S / 3 (rho0 = 1, c_s^2 = 1/3; inv_eps = 1 / porosity of the Guo-Zhao equilibrium and forcing, 1 outside
// POROUS): P = (xx, yy, zz, xy, xz, yz)
__device__ __forceinline__ void non_equilibrium_moment(const real_t* g, const real_t deviation, const real_t ux,
                                                       const real_t uy, const real_t uz, const real_t ax,
                                                       const real_t ay, const real_t az, const real_t inv_eps,
                                                       real_t* P)
{
    real_t pxx = 0.f, pyy = 0.f, pzz = 0.f, pxy = 0.f, pxz = 0.f, pyz = 0.f;
#pragma unroll
    for (int q = 1; q < 19; ++q) {
        pxx += (real_t)(LINK_X[q] * LINK_X[q]) * g[q];
        pyy += (real_t)(LINK_Y[q] * LINK_Y[q]) * g[q];
        pzz += (real_t)(LINK_Z[q] * LINK_Z[q]) * g[q];
        pxy += (real_t)(LINK_X[q] * LINK_Y[q]) * g[q];
        pxz += (real_t)(LINK_X[q] * LINK_Z[q]) * g[q];
        pyz += (real_t)(LINK_Y[q] * LINK_Z[q]) * g[q];
    }
    const real_t third = deviation / 3.f;
    P[0] = pxx - third - inv_eps * ux * ux + inv_eps * ax * ux;
    P[1] = pyy - third - inv_eps * uy * uy + inv_eps * ay * uy;
    P[2] = pzz - third - inv_eps * uz * uz + inv_eps * az * uz;
    P[3] = pxy - inv_eps * ux * uy + 0.5f * inv_eps * (ax * uy + ay * ux);
    P[4] = pxz - inv_eps * ux * uz + 0.5f * inv_eps * (ax * uz + az * ux);
    P[5] = pyz - inv_eps * uy * uz + 0.5f * inv_eps * (ay * uz + az * uy);
}

@WALL_LINK@

extern "C" __global__
void lbm3d_trt_step(const real_t* __restrict__ g_in, real_t* __restrict__ g_out, const real_t* __restrict__ vel_in,
                    real_t* __restrict__ vel_out, real_t* __restrict__ deviation_out, const bool* __restrict__ fluid,
                    const real_t* __restrict__ omega_plus, const real_t* __restrict__ omega_minus,
                    const real_t* __restrict__ force, const int* __restrict__ face_kind,
                    const real_t* __restrict__ face_values, const int wx, const int wy, const int wz,
                    const int face_length, const int relaxation_stride, const int force_stride,
                    real_t* __restrict__ omega_effective, const real_t* __restrict__ mixing_length_sq,
                    const real_t* __restrict__ model_params, unsigned int* __restrict__ clamped,
                    const real_t* __restrict__ porous, const real_t* __restrict__ phase,
                    const real_t* __restrict__ phase_derivatives, const int* __restrict__ wall_row,
                    const real_t* __restrict__ wall_fraction)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    const int n_cells = wx * wy * wz;
    if (n >= n_cells || !fluid[n]) return;
    const int k = n % wz;
    const int ij = n / wz;
    const int j = ij % wy;
    const int i = ij / wy;
    // literal tables: indexed by the unrolled q only, so they fold into immediates
    const int cx[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
    const int cy[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
    const int cz[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};
    const real_t w[19] = {1.f / 3.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f,
                         1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f,
                         1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f};
    const bool periodic[3] = {face_kind[0] == 4, face_kind[2] == 4, face_kind[4] == 4};
    real_t wp = omega_plus[n * relaxation_stride];
    real_t wm = omega_minus[n * relaxation_stride];
#if MULTIPHASE
    // two-phase properties of the clipped phase: density rho = phi + (1 - phi) r (phase 1 = 1), dynamic viscosity
    // linear in phi (tau+ - 1/2 = (phi o1 + (1 - phi) r o2) / rho, o = 3 nu of each phase), magic 3/16 per cell
    const real_t phase_raw = phase[n];
    const real_t phase_clipped = fminf(fmaxf(phase_raw, 0.f), 1.f);
    const real_t density_ratio = model_params[6];
    const real_t rho = phase_clipped + (1.f - phase_clipped) * density_ratio;
    const real_t tau_offset = (phase_clipped * model_params[12]
                              + (1.f - phase_clipped) * density_ratio * model_params[13]) / rho;
    wp = 1.f / (0.5f + tau_offset);
    wm = 1.f / (0.5f + 0.1875f / tau_offset);
#endif
#if LOCAL_RELAXATION
    const real_t face_omega = omega_effective[n];   // the rate of the previous step (pressure faces' shear term)
#else
    const real_t face_omega = wp;
#endif
#if BOUZIDI
    const int row = wall_row[n];
#endif
    real_t g[19];
#pragma unroll
    for (int q = 0; q < 19; ++q) {
        int si = i - cx[q], sj = j - cy[q], sk = k - cz[q];
        if (periodic[0]) si = wrap_once(si, wx);
        if (periodic[1]) sj = wrap_once(sj, wy);
        if (periodic[2]) sk = wrap_once(sk, wz);
        if (si >= 0 && si < wx && sj >= 0 && sj < wy && sk >= 0 && sk < wz) {
            const int s = (si * wy + sj) * wz + sk;
            const int o = q == 0 ? 0 : (q % 2 ? q + 1 : q - 1);
#if BOUZIDI
            if (fluid[s]) {
                g[q] = g_in[q * n_cells + s];
            } else {
                const real_t bounce = g_in[o * n_cells + n];
                g[q] = row < 0 ? bounce : bouzidi_value(g_in, fluid, wall_fraction[row * 18 + q - 1], q, i, j, k, n,
                                                        wx, wy, wz, periodic[0], periodic[1], periodic[2], bounce);
            }
#else
            g[q] = fluid[s] ? g_in[q * n_cells + s] : g_in[o * n_cells + n];   // halfway bounce-back off solids
#endif
        } else {
            g[q] = face_link(g_in, vel_in, fluid, face_kind, face_values, face_omega, q, i, j, k, si, sj, sk, n, wx,
                             wy, wz, face_length, periodic);
        }
    }
    real_t deviation = 0.f, momentum_x = 0.f, momentum_y = 0.f, momentum_z = 0.f;
#pragma unroll
    for (int q = 0; q < 19; ++q) {
        deviation += g[q];
        momentum_x += cx[q] * g[q];
        momentum_y += cy[q] * g[q];
        momentum_z += cz[q] * g[q];
    }
    const int force_component = force_stride ? n_cells : 1;
#if POROUS
    // Guo-Zhao generalized LBM with a diagonal permeability (porosity eps, drag D_a = eps nu / K_a per axis,
    // Forchheimer E = eps F / sqrt(K), lattice units; eps = 1, D = E = 0 outside porous regions): v = m + eps G / 2,
    // u_a = v_a / (b_a + c s), b_a = 1 + D_a / 2, c = E / 2, s = |u| (the drag implicit in u): s from the isotropic
    // closed form of the mean b, then POROUS_NEWTON Newton passes on s - |u(s)| (exact at once for isotropic D or E =
    // 0); total force a_a = eps G_a - (D_a + E s) u_a, 1/eps in the second-order equilibrium and forcing terms.
    // With a viscosity model the Darcy drag follows the effective viscosity of the previous step (D x nu_eff / nu_base,
    // lagged one step: the rate of this step needs u); a turbulence closure's eddy viscosity acts in the Brinkman
    // (lattice) stress only, the Darcy drag keeps the molecular viscosity.
    const real_t eps = porous[4 * n_cells + n];
#if VISCOSITY_MODEL
    const real_t drag_scale = (1.f / face_omega - 0.5f) / (1.f / wp - 0.5f);
#else
    const real_t drag_scale = 1.f;
#endif
    const real_t drag_x = drag_scale * porous[n];
    const real_t drag_y = drag_scale * porous[n_cells + n];
    const real_t drag_z = drag_scale * porous[2 * n_cells + n];
    const real_t bx = 1.f + 0.5f * drag_x;
    const real_t by = 1.f + 0.5f * drag_y;
    const real_t bz = 1.f + 0.5f * drag_z;
    const real_t half_inertial = 0.5f * porous[3 * n_cells + n];
    const real_t gx = force[n * force_stride];
    const real_t gy = force[force_component + n * force_stride];
    const real_t gz = force[2 * force_component + n * force_stride];
    const real_t vx = momentum_x + 0.5f * eps * gx;
    const real_t vy = momentum_y + 0.5f * eps * gy;
    const real_t vz = momentum_z + 0.5f * eps * gz;
    const real_t v_norm = sqrtf(vx * vx + vy * vy + vz * vz);
    const real_t b_mean = (bx + by + bz) / 3.f;
    real_t speed = 2.f * v_norm / (b_mean + sqrtf(b_mean * b_mean + 4.f * half_inertial * v_norm));
#pragma unroll
    for (int pass = 0; pass < POROUS_NEWTON; ++pass) {
        const real_t qx = 1.f / (bx + half_inertial * speed);
        const real_t qy = 1.f / (by + half_inertial * speed);
        const real_t qz = 1.f / (bz + half_inertial * speed);
        const real_t wx2 = vx * vx * qx * qx, wy2 = vy * vy * qy * qy, wz2 = vz * vz * qz * qz;
        const real_t u_norm = sqrtf(wx2 + wy2 + wz2);
        const real_t slope = u_norm > 0.f ? 1.f + half_inertial * (wx2 * qx + wy2 * qy + wz2 * qz) / u_norm : 1.f;
        speed = fmaxf(speed - (speed - u_norm) / slope, 0.f);
    }
    const real_t ux = vx / (bx + half_inertial * speed);
    const real_t uy = vy / (by + half_inertial * speed);
    const real_t uz = vz / (bz + half_inertial * speed);
    const real_t inertial_drag = 2.f * half_inertial * speed;
    const real_t ax = eps * gx - (drag_x + inertial_drag) * ux;
    const real_t ay = eps * gy - (drag_y + inertial_drag) * uy;
    const real_t az = eps * gz - (drag_z + inertial_drag) * uz;
    const real_t inverse_porosity = 1.f / eps;
#elif MULTIPHASE
    // velocity-based phase-field LBM (Fakhari et al. 2017; deviation = p* = p / (rho c_s^2)): force density F = the
    // external force + surface tension mu_phi grad phi + rho g - p* c_s^2 grad rho, mu_phi = 4 beta phi (phi - 1)
    // (phi - 1/2) - kappa lap phi; acceleration F / rho; then the viscous correction F_mu = nu (grad u + grad u^T) .
    // grad rho = -(1 - omega+ / 2)(1 - r) Pi . grad phi from the non-equilibrium moment Pi of u0 = m + F / (2 rho)
    const real_t dphase_x = phase_derivatives[n];
    const real_t dphase_y = phase_derivatives[n_cells + n];
    const real_t dphase_z = phase_derivatives[2 * n_cells + n];
    const real_t chemical = model_params[7] * phase_raw * (phase_raw - 1.f) * (phase_raw - 0.5f)
                           - model_params[8] * phase_derivatives[3 * n_cells + n];
    const real_t interface_force = chemical - deviation / 3.f * (1.f - density_ratio);
    const real_t fx = force[n * force_stride] + interface_force * dphase_x + rho * model_params[9];
    const real_t fy = force[force_component + n * force_stride] + interface_force * dphase_y + rho * model_params[10];
    const real_t fz = force[2 * force_component + n * force_stride] + interface_force * dphase_z
                     + rho * model_params[11];
    const real_t ax0 = fx / rho;
    const real_t ay0 = fy / rho;
    const real_t az0 = fz / rho;
    const real_t ux0 = momentum_x + 0.5f * ax0;
    const real_t uy0 = momentum_y + 0.5f * ay0;
    const real_t uz0 = momentum_z + 0.5f * az0;
    real_t P[6];
    non_equilibrium_moment(g, deviation, ux0, uy0, uz0, ax0, ay0, az0, 1.f, P);
    const real_t viscous = -(1.f - 0.5f * wp) * (1.f - density_ratio) / rho;
    const real_t vx = viscous * (P[0] * dphase_x + P[3] * dphase_y + P[4] * dphase_z);
    const real_t vy = viscous * (P[3] * dphase_x + P[1] * dphase_y + P[5] * dphase_z);
    const real_t vz = viscous * (P[4] * dphase_x + P[5] * dphase_y + P[2] * dphase_z);
    const real_t ax = ax0 + vx;
    const real_t ay = ay0 + vy;
    const real_t az = az0 + vz;
    const real_t ux = ux0 + 0.5f * vx;
    const real_t uy = uy0 + 0.5f * vy;
    const real_t uz = uz0 + 0.5f * vz;
    const real_t inverse_porosity = 1.f;
#else
    const real_t ax = force[n * force_stride];
    const real_t ay = force[force_component + n * force_stride];
    const real_t az = force[2 * force_component + n * force_stride];
    const real_t ux = momentum_x + 0.5f * ax;
    const real_t uy = momentum_y + 0.5f * ay;
    const real_t uz = momentum_z + 0.5f * az;
    const real_t inverse_porosity = 1.f;
#endif
    const real_t u_squared = ux * ux + uy * uy + uz * uz;
    const real_t u_dot_force = ux * ax + uy * ay + uz * az;
#if LOCAL_RELAXATION
    {
        // Q = |Pi| of the non-equilibrium second moment
        real_t P[6];
        non_equilibrium_moment(g, deviation, ux, uy, uz, ax, ay, az, inverse_porosity, P);
        const real_t pi_norm = sqrtf(P[0] * P[0] + P[1] * P[1] + P[2] * P[2]
                                    + 2.f * (P[3] * P[3] + P[4] * P[4] + P[5] * P[5]));
        real_t tau = 1.f / wp;
#if TURBULENCE == 3
        // k-epsilon: the lattice eddy viscosity of rans3d.ke_update in the turbulence field
        tau += 3.f * mixing_length_sq[n];
#elif TURBULENCE
        // eddy viscosity l^2 |S|, |S| = 3 Q / (sqrt(2) tau): tau = (tau0 + sqrt(tau0^2 + 18 sqrt(2) l^2 Q)) / 2
        const real_t length_sq = TURBULENCE == 1 ? model_params[0] : mixing_length_sq[n];
        tau = 0.5f * (tau + sqrtf(tau * tau + 25.455844f * length_sq * pi_norm));
#endif
#if VISCOSITY_MODEL
        {
            // generalized Newtonian nu(|S|), |S| = 3 Q / (sqrt(2) tau), tau = 1/2 + 3 nu: two fixed-point passes from
            // the previous step's tau; nu_base = the material viscosity (power-law cap, Carreau mu0, Bingham mu_p);
            // model_params [3] power-law K / Carreau nu_inf / Bingham yield stress, [4] n, [5] Carreau lambda /
            // Papanastasiou m (lattice units)
            const real_t nu_base = (tau - 0.5f) / 3.f;
            real_t tau_guess = 1.f / face_omega;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const real_t rate = 2.1213203435596424f * pi_norm / tau_guess;
#if VISCOSITY_MODEL == 1
                const real_t nu = fminf(model_params[3] * powf(fmaxf(rate, 1e-30f), model_params[4] - 1.f), nu_base);
#elif VISCOSITY_MODEL == 2
                const real_t lr = model_params[5] * rate;
                const real_t nu = model_params[3] + (nu_base - model_params[3])
                                 * powf(1.f + lr * lr, 0.5f * (model_params[4] - 1.f));
#else
                const real_t x = model_params[5] * rate;
                const real_t nu = nu_base + model_params[3] * (x > 1e-6f ? -expm1f(-x) / rate
                                                                        : model_params[5] * (1.f - 0.5f * x));
#endif
                tau_guess = 0.5f + 3.f * nu;
            }
            tau = tau_guess;
        }
#endif
        if (tau < model_params[1]) { tau = model_params[1]; atomicAdd(clamped, 1u); }
        if (tau > model_params[2]) { tau = model_params[2]; atomicAdd(clamped, 1u); }
        wp = 1.f / tau;
        wm = 1.f / (0.5f + 0.1875f / (tau - 0.5f));
        omega_effective[n] = wp;
    }
#endif
    const real_t force_scale_plus = 1.f - 0.5f * wp;
    const real_t force_scale_minus = 1.f - 0.5f * wm;
    g_out[n] = g[0] - wp * (g[0] - w[0] * (deviation - 1.5f * u_squared * inverse_porosity))
               + force_scale_plus * w[0] * (-3.f * u_dot_force * inverse_porosity);
#pragma unroll
    for (int p = 0; p < 9; ++p) {
        const int q = 2 * p + 1;
        const int o = q + 1;
        const real_t cu = cx[q] * ux + cy[q] * uy + cz[q] * uz;
        const real_t cf = cx[q] * ax + cy[q] * ay + cz[q] * az;
        const real_t equilibrium_plus = w[q] * (deviation + 4.5f * cu * cu * inverse_porosity
                                               - 1.5f * u_squared * inverse_porosity);
        const real_t equilibrium_minus = w[q] * 3.f * cu;
        const real_t relax_plus = -wp * (0.5f * (g[q] + g[o]) - equilibrium_plus)
                                 + force_scale_plus * w[q] * (9.f * cu * cf - 3.f * u_dot_force) * inverse_porosity;
        const real_t relax_minus = -wm * (0.5f * (g[q] - g[o]) - equilibrium_minus)
                                  + force_scale_minus * w[q] * 3.f * cf;
        g_out[q * n_cells + n] = g[q] + relax_plus + relax_minus;
        g_out[o * n_cells + n] = g[o] + relax_plus - relax_minus;
    }
    vel_out[n] = ux;
    vel_out[n_cells + n] = uy;
    vel_out[2 * n_cells + n] = uz;
    deviation_out[n] = deviation;
}
'''.replace('@TABLES@', _TABLES).replace('@WALL_LINK@', _WALL_LINK_SOURCE)


# ---- numpy twin of lbm3d_trt_step ----
# Small grids are bound by the number of numpy calls, so the twin batches the directions: the pull is one gather through
# an index map of the window (_PullMap, rebuilt only when the fluid mask or the face kinds change) plus lists of the
# links a gather cannot express (moving walls / velocity faces, pressure faces, Bouzidi walls); moments and collision
# run on flat (direction, cell) arrays over blocks of cells, so that their temporaries stay in the cache on large grids.
HOST_CELL_BLOCK = 2048           # cells per block (also keeps the matrix products below the usual BLAS threading size)
_GATHER_BLOCK = 1 << 18          # index entries gathered per take: one take up to ~14000 cells
_HALF = np.float32(0.5)
_ONE = np.float32(1.0)
_TWO = np.float32(2.0)
_THREE = np.float32(3.0)
_TENSOR_A = np.array([0, 1, 2, 0, 0, 1])     # components (xx, yy, zz, xy, xz, yz) of a symmetric tensor
_TENSOR_B = np.array([0, 1, 2, 1, 2, 2])
_TENSOR_FULL = np.array([0, 3, 4, 3, 1, 5, 4, 5, 2])    # the 3 x 3 rows from the six components


class _HostTables(NamedTuple):
    """Tables of the numpy twins in the dtype of the populations (float32 constants elsewhere have exact values)."""
    moment_rows: np.ndarray           # (4, 19): 1, c_x, c_y, c_z
    second_moment_rows: np.ndarray    # (6, 19): c_a c_b
    pair_links: np.ndarray            # (9, 3): c of the odd directions
    pair_weights: np.ndarray          # (9, 1)
    rest_weight: object               # scalar


_HOST_TABLES = {np.dtype(real): _HostTables(
    np.array([np.ones(N_DIRECTIONS_3D), *DIRECTIONS_3D.T], dtype=real),
    np.array([DIRECTIONS_3D[:, a] * DIRECTIONS_3D[:, b] for a, b in zip(_TENSOR_A, _TENSOR_B)], dtype=real),
    np.array(DIRECTIONS_3D[1::2], dtype=real), np.array(WEIGHTS_3D[1::2], dtype=real)[:, None], real(WEIGHTS_3D[0]))
    for real in (np.float32, np.float64)}
# a tangential derivative of face_gradient on the cells at offsets (0, +1, -1, +2, -2), by the fluid neighbours at hand:
# both sides, two above, one above, two below, one below, none
_DERIVATIVE_STENCILS = np.array([(0.0, 0.5, -0.5, 0.0, 0.0), (-1.5, 2.0, 0.0, -0.5, 0.0), (-1.0, 1.0, 0.0, 0.0, 0.0),
                                 (1.5, 0.0, -2.0, 0.0, 0.5), (1.0, 0.0, -1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0)],
                                dtype=np.float32)


class _WallLinks(NamedTuple):
    """Links from wall / velocity faces (L): gathered[target] += sum(coefficient * face_values[value])."""
    target: np.ndarray         # (L,) flat index into the (19, n) populations
    value: np.ndarray          # (3, L) flat index of the face velocity components
    coefficient: np.ndarray    # (3, L) 6 w_q c_q


class _PressureLinks(NamedTuple):
    """Links from pressure faces (L) and the P cells whose velocity gradient they read."""
    target: np.ndarray             # (L,) flat index into the (19, n) populations
    cell: np.ndarray               # (L,) window cell of the link
    value: np.ndarray              # (L,) flat index of the face density deviation
    link: np.ndarray               # (3, L) c_q
    weight: np.ndarray             # (L,) w_q
    shear_weights: np.ndarray      # (3, 3, L) c c with the normal derivative d_n u_n eliminated by continuity
    point: np.ndarray              # (L,) gradient point of the cell
    side_point: np.ndarray         # (L,) gradient point of its tangential neighbour (the cell itself without one)
    stencil_cells: np.ndarray      # (3, 5, P) cells of the derivative along axis a
    stencil_weights: np.ndarray    # (3, 3, 5, P) weights of u_b (first axis) in d_a u_b


class _SolidLinks(NamedTuple):
    """Links (L) of fluid cells whose in-window source is solid (Bouzidi walls)."""
    target: np.ndarray             # (L,) flat index into the (19, n) populations, also g_q of the cell itself
    cell: np.ndarray               # (L,) window cell
    column: np.ndarray             # (L,) q - 1, the column of the wall fraction table
    upstream: np.ndarray           # (L,) flat index of g_qbar(n + c_q)
    upstream_fluid: np.ndarray     # (L,) bool: n + c_q lies in the window and is fluid


class _PullMap(NamedTuple):
    """The pull of one fluid mask and set of face kinds: gathered = g_in.take(index), then the link lists."""
    index: np.ndarray              # (19, n) flat index into the (19, n) populations
    all_fluid: bool
    walls: object                  # _WallLinks or None
    pressure: object               # _PressureLinks or None
    solids: object                 # _SolidLinks or None (halfway walls are in the index)


def host_index_dtype(n_entries):
    """dtype of an index map of the numpy twins: intp (gathers without a conversion) while small, else int32."""
    return np.int32 if _GATHER_BLOCK < n_entries <= np.iinfo(np.int32).max else np.intp


def kept_host_map(cache, owner, key, build):
    """build(), kept in `cache` for the array `owner` (the solver's fluid mask) while key (compared by value) stays the
    same: one map per living mask array, freed with it, so a map neither goes stale nor outlives its solver."""
    ident = id(owner)
    entry = cache.get(ident)
    if entry is None or entry[0]() is not owner or entry[1] != key:
        entry = (weakref.ref(owner, lambda _: cache.pop(ident, None)), key, build())
        cache[ident] = entry
    return entry[2]


def _shifted_cells(position, shift, shape, periodic):
    """(flat index of the cells position + shift: periodic axes wrapped, else clamped to the window; bool (3, n): the
    axes along which they lie outside the window)."""
    flat, outside = 0, []
    for a in _AXES:
        moved = position[a] + shift[a]
        if periodic[a]:
            moved = moved % shape[a]
        outside.append((moved < 0) | (moved >= shape[a]))
        flat = flat * shape[a] + np.clip(moved, 0, shape[a] - 1)
    return flat, np.stack(outside)


def _joined(parts):
    """Per field of the parts (tuples of arrays): the arrays joined along their last axis."""
    return [np.concatenate(arrays, axis=-1) for arrays in zip(*parts)]


def _gradient_stencils(points, axis, inward, fluid, kinds, shape, periodic):
    """(stencil_cells, stencil_weights) of _PressureLinks at the fluid cells `points` of a face normal to `axis`: the
    kernel's face_gradient but d_n u_n (neighbours as neighbour_velocity: periodic wrap, the mirror image beyond a slip
    face with its normal component negated, none outside the window or solid)."""
    position = np.unravel_index(points, shape)
    strides = (shape[1] * shape[2], shape[2], 1)
    cells = np.empty((3, 5, points.size), dtype=np.intp)
    weights = np.empty((3, 3, 5, points.size), dtype=np.float32)
    for a in _AXES:
        size = shape[a]
        sign = np.ones((5, points.size), dtype=np.float32)
        valid = np.empty((5, points.size), dtype=bool)
        for slot, offset in enumerate((0, 1, -1, 2, -2)):
            raw = position[a] + offset
            mapped = raw
            if periodic[a]:
                mapped = raw % size
            else:
                for mirrored, image, face in ((raw < 0, -1 - raw, 2 * a), (raw >= size, 2 * size - 1 - raw, 2 * a + 1)):
                    if kinds[face] == FACE_SLIP:
                        mapped = np.where(mirrored, image, mapped)
                        sign[slot, mirrored] = -1.0
            inside = (mapped >= 0) & (mapped < size)
            cells[a, slot] = points + (np.where(inside, mapped, position[a]) - position[a]) * strides[a]
            valid[slot] = inside & fluid[cells[a, slot]]
        _, plus, minus, plus2, minus2 = valid
        if a == axis:
            inner = 1 if inward > 0 else 2
            stencil = np.zeros((5, points.size), dtype=np.float32)
            stencil[inner] = inward * valid[inner]
            stencil[0] = -stencil[inner]
        else:
            case = np.select([plus & minus, plus & plus2, plus, minus & minus2, minus], [0, 1, 2, 3, 4], 5)
            stencil = _DERIVATIVE_STENCILS[case].T
        weights[:, a] = stencil
        weights[a, a] *= sign
    return cells, weights


def _pressure_links(parts_by_face, fluid, kinds, shape, periodic):
    """_PressureLinks of {face: [(target, cell, side cell, value, link, weight, shear_weights) per direction]}."""
    links, stencils, n_points = [], [], 0
    for face, parts in parts_by_face.items():
        target, cell, side, value, link, weight, shear_weights = _joined(parts)
        points, point_of = np.unique(np.concatenate((cell, side)), return_inverse=True)
        point_of = point_of.reshape(-1) + n_points
        links.append((target, cell, value, link, weight, shear_weights, point_of[:cell.size], point_of[cell.size:]))
        inward = 1 if face % 2 == 0 else -1
        stencils.append(_gradient_stencils(points, face // 2, inward, fluid, kinds, shape, periodic))
        n_points += points.size
    return _PressureLinks(*_joined(links), *_joined(stencils))


def _build_pull_map(fluid, kinds, shape, face_length, bouzidi, real):
    """_PullMap of the flat bool mask `fluid` (the source selection of the kernel's pull loop and face_link): a fluid
    source gives its population, a solid one or a wall / velocity / pressure face the opposite population of the cell
    (then the link lists), a slip face the mirrored population upstream along the face. Lists hold fluid cells only; the
    link weights w_q in them are of dtype `real` (the other factors are exact in float32)."""
    n_cells = fluid.size
    periodic = tuple(kinds[2 * a] == FACE_PERIODIC for a in _AXES)
    cells = np.arange(n_cells, dtype=np.intp)
    position = np.unravel_index(cells, shape)
    index = np.empty((N_DIRECTIONS_3D, n_cells), dtype=host_index_dtype(N_DIRECTIONS_3D * n_cells))
    walls, pressures, solids = [], {}, []
    for q in range(N_DIRECTIONS_3D):
        link = DIRECTIONS_3D[q]
        opposite = OPPOSITE_3D[q] * n_cells
        source, outside = _shifted_cells(position, -link, shape, periodic)
        crossed = outside.sum(axis=0)
        source_fluid = fluid[source]
        entry = np.where((crossed == 0) & source_fluid, q * n_cells + source, opposite + cells)
        if bouzidi and q:
            solid = np.flatnonzero(fluid & (crossed == 0) & ~source_fluid)
            upstream, beyond = _shifted_cells([axis_position[solid] for axis_position in position], link, shape,
                                              periodic)
            solids.append((q * n_cells + solid, solid, np.full(solid.size, q - 1, dtype=np.intp), opposite + upstream,
                           fluid[upstream] & ~beyond.any(axis=0)))
        # the face of lowest rank among those crossed (ties: the lower axis)
        link_face = np.full(n_cells, -1)
        best_rank = np.full(n_cells, 1000)
        for a in _AXES:
            face = 2 * a + (0 if link[a] > 0 else 1)
            rank = _FACE_RANK_TABLE[kinds[face]]
            taken = outside[a] & (rank < best_rank)
            link_face[taken] = face
            best_rank[taken] = rank
        for face in range(6):
            on_face = np.flatnonzero(fluid & (link_face == face))
            if on_face.size == 0:
                continue
            axis = face // 2
            kind = kinds[face]
            face_position = [axis_position[on_face] for axis_position in position]
            t1, t2 = (a for a in _AXES if a != axis)
            along_face = face_position[t1] * shape[t2] + face_position[t2]
            tangential = link.copy()
            tangential[axis] = 0
            side, side_outside = _shifted_cells(face_position, -tangential, shape, periodic)
            if kind == FACE_SLIP:
                specular = (crossed[on_face] == 1) & fluid[side]
                entry[on_face[specular]] = MIRROR_3D[axis][q] * n_cells + side[specular]
            elif kind == FACE_PRESSURE:
                # D3Q19: at most one tangential component, so one tangential neighbour (mean of two gradients)
                side = np.where(fluid[side] & ~side_outside.any(axis=0), side, on_face)
                shear_weights = np.outer(link, link).astype(np.float32)
                shear_weights[t1, t1] -= shear_weights[axis, axis]
                shear_weights[t2, t2] -= shear_weights[axis, axis]
                shear_weights[axis, axis] = 0.0
                count = on_face.size
                pressures.setdefault(face, []).append((
                    q * n_cells + on_face, on_face, side, (face * N_FACE_VALUES + 3) * face_length + along_face,
                    np.repeat(link[:, None].astype(np.float32), count, axis=-1),
                    np.full(count, WEIGHTS_3D[q], dtype=real),
                    np.repeat(shear_weights[..., None], count, axis=-1)))
            else:
                components = np.arange(3)[:, None]
                coefficient = (6.0 * WEIGHTS_3D[q] * link[:, None]).astype(real)
                walls.append((q * n_cells + on_face, (face * N_FACE_VALUES + components) * face_length + along_face,
                              np.repeat(coefficient, on_face.size, axis=-1)))
        index[q] = entry
    solid_links = _SolidLinks(*_joined(solids)) if solids else None
    return _PullMap(index, bool(fluid.all()), _WallLinks(*_joined(walls)) if walls else None,
                    _pressure_links(pressures, fluid, kinds, shape, periodic) if pressures else None,
                    solid_links if solid_links is not None and solid_links.target.size else None)


_PULL_MAPS = {}     # kept_host_map store


def _pull_map_host(fluid, face_kind, shape, face_length, bouzidi, real):
    """The _PullMap of the current contents of the fluid mask and the face kinds, for populations of dtype `real`."""
    return kept_host_map(_PULL_MAPS, fluid, (shape, face_length, bouzidi, real, face_kind.tobytes(), fluid.tobytes()),
                         lambda: _build_pull_map(fluid.reshape(-1), face_kind.tolist(), shape, face_length, bouzidi,
                                                 real))


def _pull_host(pulls, g_in, vel, face_values, omega_plus, wall_row, wall_fraction, gathered):
    """Gathered populations of the step into `gathered` (19, n) (the kernel's pull loop, face_link, bouzidi_value);
    omega_plus: the pressure faces' rate, a scalar or (n,)."""
    populations = g_in.reshape(-1)
    n_directions = max(1, _GATHER_BLOCK // g_in.shape[1])
    for first in range(0, N_DIRECTIONS_3D, n_directions):
        block = slice(first, first + n_directions)
        populations.take(pulls.index[block], out=gathered[block], mode='clip')   # 'raise' would buffer out
    flat = gathered.reshape(-1)
    walls = pulls.walls
    if walls is not None:
        wall_velocity = face_values.take(walls.value)
        if wall_velocity.any():
            flat[walls.target] += np.add.reduce(walls.coefficient * wall_velocity, axis=0)
    solids = pulls.solids
    if solids is not None:
        rows = wall_row.take(solids.cell)
        fraction = wall_fraction.take(np.maximum(rows, 0) * (N_DIRECTIONS_3D - 1) + solids.column)
        delta = np.where(rows >= 0, fraction, _HALF)
        far = delta >= _HALF
        bounce = flat[solids.target]
        bounce_share = np.where(far, _HALF / np.maximum(delta, _HALF),
                                np.where(solids.upstream_fluid, _TWO * delta, _ONE))
        other = np.where(far, populations[solids.target], populations[solids.upstream])
        flat[solids.target] = bounce_share * bounce + (_ONE - bounce_share) * other
    pressure = pulls.pressure
    if pressure is not None:
        gradient = np.add.reduce(vel.take(pressure.stencil_cells, axis=1) * pressure.stencil_weights, axis=2)
        link_gradient = _HALF * (gradient[..., pressure.point] + gradient[..., pressure.side_point])
        shear = np.add.reduce(link_gradient * pressure.shear_weights, axis=(0, 1))
        velocity = vel.take(pressure.cell, axis=1)
        link_velocity = _row_dot(pressure.link, velocity)
        omega = omega_plus[pressure.cell] if omega_plus.ndim else omega_plus
        equilibrium = (face_values.take(pressure.value) + np.float32(4.5) * link_velocity * link_velocity
                       - np.float32(1.5) * _row_dot(velocity, velocity))
        flat[pressure.target] = (_TWO * pressure.weight * equilibrium - flat[pressure.target]
                                 - np.float32(6.0) * (_ONE / omega - _HALF) * pressure.weight * shear)


# The per-cell functions below take one block of m cells: gathered (19, m), velocity (3, m), force (3, m) or (3, 1).
def _row_dot(a, b):
    """sum over the first axis of a b."""
    return np.add.reduce(a * b, axis=0)


def _macros_host(gathered, force):
    """(density deviation, lattice velocity (3, m)) of the gathered populations: u = sum c g + a / 2."""
    deviation, momentum = _moments_host(gathered)
    return deviation, momentum + _HALF * force


def _moments_host(gathered):
    """(density deviation (m,), momentum sum c g (3, m)) of the gathered populations."""
    moments = np.matmul(_HOST_TABLES[gathered.dtype].moment_rows, gathered)
    return moments[0], moments[1:]


def porous_macros_host(gathered, force, porous, shape, drag_scale=None):
    """(deviation, velocity, total force, 1 / porosity) of the POROUS kernel branch (Guo-Zhao, diagonal permeability):
    v = m + eps G / 2, u_a = v_a / (b_a + c s) with s = |u| (closed form of the mean b, then POROUS_NEWTON_PASSES Newton
    passes), a_a = eps G_a - (D_a + E s) u_a; porous = (D_x, D_y, D_z, E, eps) per cell; drag_scale: the viscosity
    model's nu_eff / nu_base per cell (None = 1)."""
    deviation, momentum = _moments_host(gathered)
    porous = porous.reshape((N_POROUS_VALUES,) + tuple(shape))
    drag = porous[:3] if drag_scale is None else drag_scale * porous[:3]
    b = _ONE + _HALF * drag
    half_inertial = _HALF * porous[3]
    eps = porous[4]
    driving = eps * force
    v = momentum + _HALF * driving
    v_squared = v * v
    v_norm = np.sqrt(np.add.reduce(v_squared, axis=0))
    b_mean = np.add.reduce(b, axis=0) / _THREE
    speed = _TWO * v_norm / (b_mean + np.sqrt(b_mean * b_mean + np.float32(4.0) * half_inertial * v_norm))
    with np.errstate(divide='ignore', invalid='ignore'):
        for _ in range(POROUS_NEWTON_PASSES):
            q = _ONE / (b + half_inertial * speed)
            w2 = v_squared * q * q
            u_norm = np.sqrt(np.add.reduce(w2, axis=0))
            slope = np.where(u_norm > _ZERO, _ONE + half_inertial * _row_dot(w2, q) / u_norm, _ONE)
            speed = np.maximum(speed - (speed - u_norm) / slope, _ZERO)
    velocity = v / (b + half_inertial * speed)
    total = driving - (drag + _TWO * half_inertial * speed) * velocity
    return deviation, velocity, total, _ONE / eps


def non_equilibrium_host(gathered, deviation, velocity, force, inverse_porosity=np.float32(1.0)):
    """(6, m) = (xx, yy, zz, xy, xz, yz) of the Guo-corrected non-equilibrium second moment Pi = sum c c g - dev/3 I -
    (u u - (a u + u a) / 2) / eps (the kernel's non_equilibrium_moment)."""
    u_a, u_b = velocity[_TENSOR_A], velocity[_TENSOR_B]
    moments = np.matmul(_HOST_TABLES[gathered.dtype].second_moment_rows, gathered)
    moments[:3] -= deviation / _THREE
    moments -= inverse_porosity * (u_a * u_b - _HALF * (force[_TENSOR_A] * u_b + force[_TENSOR_B] * u_a))
    return moments


def strain_norm_host(gathered, deviation, velocity, force, inverse_porosity=np.float32(1.0)):
    """Q = |Pi| of the non-equilibrium second moment (the kernel's LOCAL_RELAXATION block)."""
    squares = non_equilibrium_host(gathered, deviation, velocity, force, inverse_porosity)
    squares *= squares
    return np.sqrt(np.add.reduce(squares[:3], axis=0) + _TWO * np.add.reduce(squares[3:], axis=0))


def multiphase_rates_host(phase, model_params):
    """(clipped phase, lattice density rho, omega+, omega-) per cell of the kernel's MULTIPHASE block."""
    one, half = np.float32(1.0), np.float32(0.5)
    clipped = np.minimum(np.maximum(phase, _ZERO), one)
    ratio = model_params[6]
    rho = clipped + (one - clipped) * ratio
    offset = (clipped * model_params[12] + (one - clipped) * ratio * model_params[13]) / rho
    return clipped, rho, one / (half + offset), one / (half + np.float32(0.1875) / offset)


def multiphase_macros_host(gathered, force, phase, derivatives, rho, omega_plus, model_params):
    """(deviation, velocity, total acceleration) of the MULTIPHASE kernel branch (velocity-based phase-field LBM):
    interface, gravity and pressure-gradient forces over rho, then the viscous correction of the density gradient."""
    deviation, momentum = _moments_host(gathered)
    ratio = model_params[6]
    gradient = derivatives[:3]
    chemical = model_params[7] * phase * (phase - _ONE) * (phase - _HALF) - model_params[8] * derivatives[3]
    interface_force = chemical - deviation / _THREE * (_ONE - ratio)
    accel = (force + interface_force * gradient + rho * model_params[9:12, None]) / rho
    velocity = momentum + _HALF * accel
    stress = non_equilibrium_host(gathered, deviation, velocity, accel)[_TENSOR_FULL].reshape(3, 3, -1)
    viscous = -(_ONE - _HALF * omega_plus) * (_ONE - ratio) / rho
    correction = viscous * np.add.reduce(stress * gradient, axis=1)
    accel += correction
    velocity += _HALF * correction
    return deviation, velocity, accel


def _model_viscosity_host(viscosity_model, rate, nu_base, model_params):
    """Lattice kinematic viscosity of a generalized Newtonian model at the lattice shear rate (the kernel's
    VISCOSITY_MODEL branches)."""
    one, half = np.float32(1.0), np.float32(0.5)
    if viscosity_model == 1:
        return np.minimum(model_params[3] * np.maximum(rate, np.float32(1e-30)) ** (model_params[4] - one), nu_base)
    if viscosity_model == 2:
        lr = model_params[5] * rate
        return model_params[3] + (nu_base - model_params[3]) * (one + lr * lr) ** (half * (model_params[4] - one))
    x = model_params[5] * rate
    with np.errstate(divide='ignore', invalid='ignore'):
        regularised = np.where(x > np.float32(1e-6), -np.expm1(-x) / rate, model_params[5] * (one - half * x))
    return nu_base + model_params[3] * regularised


def _local_rates_host(turbulence, viscosity_model, omega_plus, previous_omega, pi_norm, mixing_length_sq, model_params,
                      clamped, fluid):
    """(omega+, omega-) of the local relaxation time (eddy viscosity or generalized Newtonian viscosity), clamped to
    model_params[1:3] (clamped counts the fluid cells clamped, as the kernel's atomics)."""
    tau = np.float32(1.0) / omega_plus * np.ones_like(pi_norm)
    if turbulence == 3:
        tau = tau + np.float32(3.0) * mixing_length_sq
    elif turbulence:
        length_sq = model_params[0] if turbulence == 1 else mixing_length_sq
        tau = np.float32(0.5) * (tau + np.sqrt(tau * tau + np.float32(25.455844) * length_sq * pi_norm))
    if viscosity_model:
        nu_base = (tau - np.float32(0.5)) / np.float32(3.0)
        tau_guess = np.float32(1.0) / previous_omega
        for _ in range(2):
            rate = pi_norm.dtype.type(2.1213203435596424) * pi_norm / tau_guess
            tau_guess = np.float32(0.5) + np.float32(3.0) * _model_viscosity_host(viscosity_model, rate, nu_base,
                                                                                  model_params)
        tau = tau_guess
    low, high = model_params[1], model_params[2]
    clamped[0] += int(np.count_nonzero(fluid & ((tau < low) | (tau > high))))
    tau = np.minimum(np.maximum(tau, low), high)
    return np.float32(1.0) / tau, np.float32(1.0) / (np.float32(0.5) + np.float32(0.1875) / (tau - np.float32(0.5)))


def _collide_host(gathered, deviation, velocity, force, omega_plus, omega_minus, inverse_porosity=np.float32(1.0)):
    """TRT collision with Guo forcing of the gathered populations in place, the nine direction pairs at once (the
    kernel's arithmetic; inverse_porosity: the POROUS branch's 1 / eps on the second-order terms)."""
    _, _, pair_links, pair_weights, rest_weight = _HOST_TABLES[gathered.dtype]
    rest, first, second = gathered[0], gathered[1::2], gathered[2::2]
    u_dot_force = _THREE * _row_dot(velocity, force)
    isotropic = deviation - np.float32(1.5) * _row_dot(velocity, velocity) * inverse_porosity
    scale_plus = (_ONE - _HALF * omega_plus) * inverse_porosity
    scale_minus = _ONE - _HALF * omega_minus
    rest -= omega_plus * (rest - rest_weight * isotropic) + scale_plus * rest_weight * u_dot_force
    link_velocity = np.matmul(pair_links, velocity)
    link_force = np.matmul(pair_links, force)             # (9, m), or (9, 1) of a uniform force
    # relax+ = -omega+ ((g_q + g_qbar) / 2 - equilibrium+) + forcing+
    relax_plus = link_velocity * link_velocity
    relax_plus *= np.float32(4.5) * inverse_porosity
    relax_plus += isotropic
    relax_plus *= pair_weights
    half_sum = first + second
    half_sum *= _HALF
    relax_plus -= half_sum
    relax_plus *= omega_plus
    forcing = link_velocity * link_force
    forcing *= np.float32(9.0)
    forcing -= u_dot_force
    forcing *= pair_weights * scale_plus
    relax_plus += forcing
    # relax- = -omega- ((g_q - g_qbar) / 2 - equilibrium-) + forcing-
    half_difference = first - second
    half_difference *= _HALF
    relax_minus = link_velocity
    relax_minus *= _THREE * pair_weights
    relax_minus -= half_difference
    relax_minus *= omega_minus
    relax_minus += _THREE * pair_weights * scale_minus * link_force
    first += relax_plus
    first += relax_minus
    second += relax_plus
    second -= relax_minus


def _cells_of(value, cells):
    """The block `cells` of a per-cell array, or the scalar itself."""
    return value[cells] if value.ndim else value


def _step_host(turbulence, viscosity_model, porous_media=0, multiphase=0, bouzidi=0):
    """numpy twin of lbm3d_trt_step compiled with TURBULENCE = turbulence (0 none, 1 Smagorinsky, 2 mixing length),
    VISCOSITY_MODEL = viscosity_model (0 Newtonian, 1 power law, 2 Carreau, 3 Bingham-Papanastasiou), POROUS =
    porous_media (0 / 1), MULTIPHASE = multiphase (0 / 1) and BOUZIDI = bouzidi (0 / 1)."""
    local = bool(turbulence or viscosity_model)

    def lbm3d_trt_step_host(g_in, g_out, vel_in, vel_out, deviation_out, fluid, omega_plus, omega_minus, force,
                            face_kind, face_values, wx, wy, wz, face_length, relaxation_stride, force_stride,
                            omega_effective, mixing_length_sq, model_params, clamped, porous, phase,
                            phase_derivatives, wall_row, wall_fraction):
        shape = (int(wx), int(wy), int(wz))
        n_cells = shape[0] * shape[1] * shape[2]
        pulls = _pull_map_host(fluid, face_kind, shape, int(face_length), bool(bouzidi), g_in.dtype)
        # flat (direction / component, cell) views; a solid cell is never written
        fluid = fluid.reshape(-1)
        g_in, g_out = g_in.reshape(N_DIRECTIONS_3D, n_cells), g_out.reshape(N_DIRECTIONS_3D, n_cells)
        vel_in, vel_out = vel_in.reshape(3, n_cells), vel_out.reshape(3, n_cells)
        deviation_out = deviation_out.reshape(-1)
        omega_plus, omega_minus = omega_plus.reshape(-1), omega_minus.reshape(-1)
        if not relaxation_stride:
            omega_plus, omega_minus = omega_plus[0], omega_minus[0]
        force = force.reshape(3, -1)
        if multiphase:
            phase = phase.reshape(-1)
            phase_derivatives = phase_derivatives.reshape(4, n_cells)
            _, density, omega_plus, omega_minus = multiphase_rates_host(phase, model_params)
        if porous_media:
            porous = porous.reshape(N_POROUS_VALUES, n_cells)
        if local:
            omega_effective = omega_effective.reshape(-1)
        mixing_length_sq = mixing_length_sq.reshape(-1) if turbulence in (2, 3) else None
        gathered = g_out if pulls.all_fluid else np.empty_like(g_in)
        _pull_host(pulls, g_in, vel_in, face_values, omega_effective if local else omega_plus, wall_row, wall_fraction,
                   gathered)
        for start in range(0, n_cells, HOST_CELL_BLOCK):
            cells = slice(start, start + HOST_CELL_BLOCK)
            g = gathered[:, cells]
            block_fluid = fluid[cells]
            accel = force[:, cells] if force_stride else force
            wp, wm = _cells_of(omega_plus, cells), _cells_of(omega_minus, cells)
            inverse_porosity = _ONE
            if porous_media:
                drag_scale = None
                if viscosity_model:
                    with np.errstate(divide='ignore', invalid='ignore'):
                        drag_scale = (_ONE / omega_effective[cells] - _HALF) / (_ONE / wp - _HALF)
                deviation, velocity, accel, inverse_porosity = porous_macros_host(g, accel, porous[:, cells],
                                                                                  block_fluid.shape, drag_scale)
            elif multiphase:
                deviation, velocity, accel = multiphase_macros_host(g, accel, phase[cells], phase_derivatives[:, cells],
                                                                    density[cells], wp, model_params)
            else:
                deviation, velocity = _macros_host(g, accel)
            written = True if pulls.all_fluid else block_fluid
            if local:
                pi_norm = strain_norm_host(g, deviation, velocity, accel, inverse_porosity)
                wp, wm = _local_rates_host(turbulence, viscosity_model, wp, omega_effective[cells], pi_norm,
                                           None if mixing_length_sq is None else mixing_length_sq[cells], model_params,
                                           clamped, block_fluid)
                np.copyto(omega_effective[cells], wp, where=written)
            _collide_host(g, deviation, velocity, accel, wp, wm, inverse_porosity)
            if not pulls.all_fluid:
                np.copyto(g_out[:, cells], g, where=written)
            np.copyto(vel_out[:, cells], velocity, where=written)
            np.copyto(deviation_out[cells], deviation, where=written)
    return lbm3d_trt_step_host


_STEP_KERNELS_3D = {}


def step_kernel_3d(turbulence=0, viscosity_model=0, porous_media=0, multiphase=0, bouzidi=0):
    """lbm3d_trt_step twin (a RawKernel per real type + numpy twin) of a turbulence closure (0 none, 1 Smagorinsky LES
    with l^2 = model_params[0], 2 mixing length with the per-cell l^2, 3 k-epsilon with the per-cell lattice nu_t in
    the same argument) or a generalized Newtonian viscosity (0 Newtonian, 1 power law, 2 Carreau, 3
    Bingham-Papanastasiou; not both), or porous media (porous_media 1: the per-cell (D_x, D_y, D_z, E, eps) of the
    porous argument; with Smagorinsky / mixing length (eddy viscosity in the Brinkman stress only) or a viscosity
    model (Darcy drag x nu_eff / nu_base of the previous step), not k-epsilon), or a two-phase field (multiphase 1:
    the phase and its derivatives (d/dx, d/dy, d/dz, lap) of the last two arguments, model_params[6:14]; no local
    relaxation, no porous media). bouzidi 1: interpolated wall links of the wall_row / wall_fraction arguments (any
    variant; else they are never read). Built and registered on first use."""
    key = (int(turbulence), int(viscosity_model), int(bool(porous_media)), int(bool(multiphase)), int(bool(bouzidi)))
    if key[0] and key[1]:
        raise ValueError(f'a step kernel takes a turbulence closure or a viscosity model, not both: got {key}')
    if key[3] and (key[0] or key[1] or key[2]):
        raise ValueError('a multiphase step kernel takes no turbulence closure, viscosity model or porous media: got '
                         f'{key}')
    if key[2] and key[0] == 3:
        raise ValueError(f'a porous step kernel takes no k-epsilon closure (no porous k / eps sources): got {key}')
    if key not in _STEP_KERNELS_3D:
        defines = (f'#define TURBULENCE {key[0]}\n#define VISCOSITY_MODEL {key[1]}\n'
                   f'#define LOCAL_RELAXATION {int(bool(key[0] or key[1]))}\n#define POROUS {key[2]}\n'
                   f'#define MULTIPHASE {key[3]}\n#define POROUS_NEWTON {POROUS_NEWTON_PASSES}\n'
                   f'#define BOUZIDI {key[4]}\n')
        name = (f'fluid.lbm3d_trt_step_t{key[0]}_v{key[1]}' + ('_p1' if key[2] else '') + ('_m1' if key[3] else '')
                + ('_b1' if key[4] else ''))
        _STEP_KERNELS_3D[key] = real_raw_twin(name, defines + _STEP_SOURCE, 'lbm3d_trt_step', _step_host(*key),
                                              float_literals=True)
    return _STEP_KERNELS_3D[key]



# Momentum exchange on the interior solids (one thread per wall row of bouzidi.wall_links_3d, cell wall_cells[r]): every
# link whose in-window source n - c_q is solid carried g*_qbar(n) of the previous step into the wall and brought back
# the pulled g_q(n) (bouzidi_value; delta 1/2 = halfway), so the solid takes -c_q (g*_qbar + g_q); x the cell's mass
# density into out (3, n_rows) [kg/m^3 x lattice momentum per step; the solver sums and scales by dx^4 / dt^2]. g_in =
# the input buffer of the latest step (shifted populations: the uniform reference pressure, whose closed-surface sum
# is 0, drops out). Outer-face links (face rules) are not counted.
_WALL_FORCE_SOURCE = r"""
@TABLES@
@WALL_LINK@

extern "C" __global__
void lbm3d_wall_force(const real_t* __restrict__ g_in, const bool* __restrict__ fluid,
                      const int* __restrict__ face_kind, const int* __restrict__ wall_cells,
                      const real_t* __restrict__ wall_fraction, const real_t* __restrict__ mass_density,
                      const int n_rows, const int wx, const int wy, const int wz, real_t* __restrict__ out)
{
    const int r = blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n_rows) return;
    const int n_cells = wx * wy * wz;
    const int n = wall_cells[r];
    const int k = n % wz;
    const int ij = n / wz;
    const int j = ij % wy;
    const int i = ij / wy;
    const bool periodic_x = face_kind[0] == 4, periodic_y = face_kind[2] == 4, periodic_z = face_kind[4] == 4;
    real_t fx = 0.f, fy = 0.f, fz = 0.f;
    for (int q = 1; q < 19; ++q) {
        int si = i - LINK_X[q], sj = j - LINK_Y[q], sk = k - LINK_Z[q];
        if (periodic_x) si = wrap_once(si, wx);
        if (periodic_y) sj = wrap_once(sj, wy);
        if (periodic_z) sk = wrap_once(sk, wz);
        if (si < 0 || si >= wx || sj < 0 || sj >= wy || sk < 0 || sk >= wz) continue;
        if (fluid[(si * wy + sj) * wz + sk]) continue;
        const real_t bounce = g_in[LINK_OPPOSITE[q] * n_cells + n];
        const real_t total = bounce + bouzidi_value(g_in, fluid, wall_fraction[r * 18 + q - 1], q, i, j, k, n, wx, wy,
                                                   wz, periodic_x, periodic_y, periodic_z, bounce);
        fx -= LINK_X[q] * total;
        fy -= LINK_Y[q] * total;
        fz -= LINK_Z[q] * total;
    }
    const real_t density = mass_density[n];
    out[r] = fx * density;
    out[n_rows + r] = fy * density;
    out[2 * n_rows + r] = fz * density;
}
""".replace('@TABLES@', _TABLES).replace('@WALL_LINK@', _WALL_LINK_SOURCE)


def _wall_force_host(g_in, fluid, face_kind, wall_cells, wall_fraction, mass_density, n_rows, wx, wy, wz, out):
    shape = (int(wx), int(wy), int(wz))
    n_rows = int(n_rows)
    periodic = tuple(int(face_kind[2 * a]) == FACE_PERIODIC for a in _AXES)
    g_in = g_in.reshape((N_DIRECTIONS_3D,) + shape)
    fluid = fluid.reshape(shape)
    out = out.reshape(3, -1)
    out[:, :n_rows] = _ZERO
    if n_rows == 0:
        return
    index = np.unravel_index(wall_cells[:n_rows].astype(np.int64), shape)
    fractions = wall_fraction.reshape(-1, N_DIRECTIONS_3D - 1)[:n_rows]
    sums = np.zeros((3, n_rows), dtype=g_in.dtype)
    for q in range(1, N_DIRECTIONS_3D):
        link = DIRECTIONS_3D[q]
        source, inside = [], np.ones(n_rows, dtype=bool)
        upstream, upstream_inside = [], np.ones(n_rows, dtype=bool)
        for a in _AXES:
            back, ahead = index[a] - link[a], index[a] + link[a]
            if periodic[a]:
                back, ahead = np.mod(back, shape[a]), np.mod(ahead, shape[a])
            else:
                inside &= (back >= 0) & (back < shape[a])
                upstream_inside &= (ahead >= 0) & (ahead < shape[a])
            source.append(np.clip(back, 0, shape[a] - 1))
            upstream.append(np.clip(ahead, 0, shape[a] - 1))
        solid = inside & ~fluid[tuple(source)]
        if not solid.any():
            continue
        bounce = g_in[OPPOSITE_3D[q]][index]
        delta = fractions[:, q - 1]
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            far = (_HALF / delta) * bounce + (_ONE - _HALF / delta) * g_in[q][index]
            near = np.where(upstream_inside & fluid[tuple(upstream)],
                            _TWO * delta * bounce + (_ONE - _TWO * delta) * g_in[OPPOSITE_3D[q]][tuple(upstream)],
                            bounce)
        total = np.where(solid, bounce + np.where(delta >= _HALF, far, near), _ZERO)
        for a in _AXES:
            if link[a]:
                sums[a] -= np.float32(link[a]) * total
    out[:, :n_rows] = sums * mass_density.reshape(-1)[wall_cells[:n_rows]]


wall_force_3d = real_raw_twin('fluid.lbm3d_wall_force', _WALL_FORCE_SOURCE, 'lbm3d_wall_force', _wall_force_host,
                              float_literals=True)

# Lattice -> SI on the window (outputs: window views of the full-grid fields): u = u_lat dx/dt, pressure = (rho - 1)
# c_s^2 rho_SI (dx/dt)^2 (pressure_scale = (dx/dt)^2 / 3), all 0 in solid cells. T = the lattice's dtype (the
# overloaded sqrt, fmin, fmax: float for float).
_to_physical_3d_gpu = cp.ElementwiseKernel(
    'T lattice_x, T lattice_y, T lattice_z, T deviation, bool fluid, T mass_density, T velocity_scale, '
    'T pressure_scale',
    'float32 velocity_x, float32 velocity_y, float32 velocity_z, float32 speed, float32 pressure',
    '''
    if (fluid) {
        const T scaled_x = lattice_x * velocity_scale;
        const T scaled_y = lattice_y * velocity_scale;
        const T scaled_z = lattice_z * velocity_scale;
        velocity_x = scaled_x;
        velocity_y = scaled_y;
        velocity_z = scaled_z;
        speed = sqrt(scaled_x * scaled_x + scaled_y * scaled_y + scaled_z * scaled_z);
        pressure = deviation * pressure_scale * mass_density;
    } else {
        velocity_x = 0.0f; velocity_y = 0.0f; velocity_z = 0.0f; speed = 0.0f; pressure = 0.0f;
    }
    ''',
    'fluid3d_lattice_to_physical')


def _to_physical_3d_host(lattice_x, lattice_y, lattice_z, deviation, fluid, mass_density, velocity_scale,
                         pressure_scale, velocity_x, velocity_y, velocity_z, speed, pressure):
    scaled = [component * velocity_scale for component in (lattice_x, lattice_y, lattice_z)]
    for target, value in zip((velocity_x, velocity_y, velocity_z), scaled):
        target[...] = np.where(fluid, value, _ZERO)
    speed[...] = np.where(fluid, np.sqrt(scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2]),
                          _ZERO)
    pressure[...] = np.where(fluid, deviation * pressure_scale * mass_density, _ZERO)


to_physical_3d = twin('fluid.lattice3d_to_physical', _to_physical_3d_gpu, _to_physical_3d_host)

# to_physical_3d of a two-phase lattice (published every time step): the mass density rho1 (c + (1 - c) ratio) of the
# clipped phase c in the same kernel
_to_physical_two_phase_3d_gpu = cp.ElementwiseKernel(
    'T lattice_x, T lattice_y, T lattice_z, T deviation, bool fluid, T phase, T first_density, T density_ratio, '
    'T velocity_scale, T pressure_scale',
    'float32 velocity_x, float32 velocity_y, float32 velocity_z, float32 speed, float32 pressure',
    '''
    if (fluid) {
        const T clipped = fmin(fmax(phase, (T)0.0f), (T)1.0f);
        const T scaled_x = lattice_x * velocity_scale;
        const T scaled_y = lattice_y * velocity_scale;
        const T scaled_z = lattice_z * velocity_scale;
        velocity_x = scaled_x;
        velocity_y = scaled_y;
        velocity_z = scaled_z;
        speed = sqrt(scaled_x * scaled_x + scaled_y * scaled_y + scaled_z * scaled_z);
        pressure = deviation * pressure_scale * (first_density * (clipped + (1.0f - clipped) * density_ratio));
    } else {
        velocity_x = 0.0f; velocity_y = 0.0f; velocity_z = 0.0f; speed = 0.0f; pressure = 0.0f;
    }
    ''',
    'fluid3d_two_phase_to_physical')


def _to_physical_two_phase_3d_host(lattice_x, lattice_y, lattice_z, deviation, fluid, phase, first_density,
                                   density_ratio, velocity_scale, pressure_scale, velocity_x, velocity_y, velocity_z,
                                   speed, pressure):
    clipped = np.minimum(np.maximum(phase, _ZERO), _ONE)
    density = first_density * (clipped + (_ONE - clipped) * density_ratio)
    _to_physical_3d_host(lattice_x, lattice_y, lattice_z, deviation, fluid, density, velocity_scale, pressure_scale,
                         velocity_x, velocity_y, velocity_z, speed, pressure)


to_physical_two_phase_3d = twin('fluid.lattice3d_two_phase_to_physical', _to_physical_two_phase_3d_gpu,
                                _to_physical_two_phase_3d_host)

# Steady / health check of FluidPhysics3D in one pass: maxima (lattice.MAXIMA_DTYPES: the bits of non-negative real_t,
# whose order is the float order, NaN above inf) = (max |u_c - saved_c| over the three components, max u^2), then saved
# = velocity (velocity, saved: (3, n_cells) contiguous; saved may be the velocity itself: change 0); maxima zero before
# the launch.
_VELOCITY_CHECK_SOURCE = REAL_BITS_SOURCE + r'''
__device__ __forceinline__ bits_t larger_bits(const bits_t a, const bits_t b) { return a > b ? a : b; }

extern "C" __global__
void lattice3d_velocity_check(const real_t* velocity, real_t* saved, bits_t* __restrict__ maxima, const int n_cells)
{
    bits_t change = 0u, speed_squared = 0u;
    for (int cell = blockIdx.x * blockDim.x + threadIdx.x; cell < n_cells; cell += gridDim.x * blockDim.x) {
        real_t u_squared = 0.f;
        for (int c = 0; c < 3; ++c) {
            const real_t value = velocity[c * n_cells + cell];
            change = larger_bits(change, REAL_BITS(fabsf(value - saved[c * n_cells + cell])));
            u_squared += value * value;
            saved[c * n_cells + cell] = value;
        }
        speed_squared = larger_bits(speed_squared, REAL_BITS(fabsf(u_squared)));
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        change = larger_bits(change, __shfl_down_sync(0xffffffffu, change, offset));
        speed_squared = larger_bits(speed_squared, __shfl_down_sync(0xffffffffu, speed_squared, offset));
    }
    if ((threadIdx.x & 31) == 0) {
        atomicMax(maxima, change);
        atomicMax(maxima + 1, speed_squared);
    }
}
'''


def _velocity_check_host(velocity, saved, maxima, n_cells):
    values = maxima.view(velocity.dtype)
    values[0] = np.abs(velocity - saved).max()
    values[1] = np.abs((velocity * velocity).sum(axis=0)).max()
    saved[...] = velocity


velocity_check_3d = real_raw_twin('fluid.lattice3d_velocity_check', _VELOCITY_CHECK_SOURCE, 'lattice3d_velocity_check',
                                  _velocity_check_host, float_literals=True)


def equilibrium_directions_3d(deviation, velocity):
    """Shifted He-Luo equilibrium g_q = w_q (rho - 1 + 3 c.u + 4.5 (c.u)^2 - 1.5 u^2) one direction at a time:
    yields (q, g_q) of the window shape (velocity (3, *shape)); the caller stores each before the next."""
    ux, uy, uz = velocity
    u_squared = ux * ux + uy * uy + uz * uz
    for q in range(N_DIRECTIONS_3D):
        cx, cy, cz = (float(value) for value in DIRECTIONS_3D[q])
        cu = cx * ux + cy * uy + cz * uz
        yield q, float(WEIGHTS_3D[q]) * (deviation + 3.0 * cu + 4.5 * cu * cu - 1.5 * u_squared)


