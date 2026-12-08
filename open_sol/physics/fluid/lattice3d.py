"""D3Q19 lattice-Boltzmann kernels of FluidPhysics3D (fluid_flow_3d): TRT collision (magic parameter 3/16), He-Luo
incompressible equilibrium on shifted populations g = f - w, Guo forcing, pull streaming with the face rules fused in;
every kernel a core.kernels twin (numpy twin of the same call on the cpu backend; no numba twin). The step compiles per
local-relaxation model: turbulence closures (Smagorinsky, mixing length) or generalized Newtonian viscosities; and per
porous media (POROUS: the Guo-Zhao generalized model with per-cell porosity, diagonal (anisotropic) Darcy and
Forchheimer drag) and a two-phase
field with a density ratio (MULTIPHASE: velocity-based phase-field LBM, phase_field3d supplies the phase derivatives);
and per wall model of interior solids (BOUZIDI: linear interpolated bounce-back at the wall fractions of
bouzidi.wall_links_3d, else halfway). lbm3d_wall_force: the momentum-exchange force on interior solids."""
import numpy as np

from ...core.backend import cp
from ...core.kernels import raw_twin, twin
from .lattice import FACE_PERIODIC, FACE_PRESSURE, FACE_SLIP, FACE_VELOCITY, FACE_WALL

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
PAIR_FIRST_3D = tuple(range(1, N_DIRECTIONS_3D, 2))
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
    _c_table('float LINK_WEIGHT[19]', [f'{value!r}f' for value in WEIGHTS_3D.astype(np.float32).tolist()]),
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
__device__ __noinline__ float bouzidi_value(const float* __restrict__ g_in, const bool* __restrict__ fluid,
                                            const float delta, const int q, const int i, const int j, const int k,
                                            const int n, const int wx, const int wy, const int wz,
                                            const bool periodic_x, const bool periodic_y, const bool periodic_z,
                                            const float bounce)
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
__device__ bool neighbour_velocity(const float* vel, const bool* fluid, const int* face_kind, const int i,
                                   const int j, const int k, const int wx, const int wy, const int wz,
                                   const bool* periodic, float* u)
{
    int cell[3] = {i, j, k};
    const int size[3] = {wx, wy, wz};
    float sign[3] = {1.f, 1.f, 1.f};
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

__device__ bool offset_velocity(const float* vel, const bool* fluid, const int* face_kind, const int i, const int j,
                                const int k, const int axis, const int offset, const int wx, const int wy,
                                const int wz, const bool* periodic, float* u)
{
    return neighbour_velocity(vel, fluid, face_kind, i + (axis == 0 ? offset : 0), j + (axis == 1 ? offset : 0),
                              k + (axis == 2 ? offset : 0), wx, wy, wz, periodic, u);
}

// previous-step velocity gradient G[a * 3 + b] = d_a u_b at fluid cell (i, j, k) of a face normal to `axis` (inward
// +1 / -1): tangential derivatives central, else one-sided second order (two fluid cells on one side), else first
// order, else 0; the normal derivative one-sided inward (0 without a fluid inward neighbour), d_n u_n from
// continuity -(d_t1 u_t1 + d_t2 u_t2)
__device__ void face_gradient(const float* vel, const bool* fluid, const int* face_kind, const int axis,
                              const int inward, const int i, const int j, const int k, const int wx, const int wy,
                              const int wz, const bool* periodic, float* G)
{
    const int n_cells = wx * wy * wz;
    const int s0 = (i * wy + j) * wz + k;
    float u0[3], up[3], um[3], u2[3];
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
__device__ __noinline__ float face_link(const float* __restrict__ g_in, const float* __restrict__ vel,
                                        const bool* __restrict__ fluid, const int* __restrict__ face_kind,
                                        const float* __restrict__ face_values, const float wp, const int q,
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
    const float bounce = g_in[LINK_OPPOSITE[q] * n_cells + n];
    const int link[3] = {LINK_X[q], LINK_Y[q], LINK_Z[q]};
    if (kind == 1) {   // slip
        if (crossed > 1) return bounce;
        int m[3] = {si, sj, sk};
        m[axis] = cell[axis];
        const int s = (m[0] * wy + m[1]) * wz + m[2];
        return fluid[s] ? g_in[LINK_MIRROR[axis * 19 + q] * n_cells + s] : bounce;
    }
    const int position = axis == 0 ? j * wz + k : (axis == 1 ? i * wz + k : i * wy + j);
    const float* values = face_values + face * 4 * face_length;
    const float weight = LINK_WEIGHT[q];
    if (kind == 3) {   // pressure
        float G[9], side_gradient[9];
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
        const float ux = vel[n], uy = vel[n_cells + n], uz = vel[2 * n_cells + n];
        const float cu = link[0] * ux + link[1] * uy + link[2] * uz;
        float shear = 0.f;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) shear += (float)(link[a] * link[b]) * G[3 * a + b];
        return -bounce + 2.f * weight * (values[3 * face_length + position] + 4.5f * cu * cu
                                         - 1.5f * (ux * ux + uy * uy + uz * uz))
               - 6.f * (1.f / wp - 0.5f) * weight * shear;
    }
    // wall / velocity
    const float cu = link[0] * values[position] + link[1] * values[face_length + position]
                     + link[2] * values[2 * face_length + position];
    return bounce + 6.f * weight * cu;
}

// non-equilibrium second moment with the Guo correction: Pi = sum c c g - dev/3 I - (u u - (a u + u a) / 2) / eps =
// -2 tau S / 3 (rho0 = 1, c_s^2 = 1/3; inv_eps = 1 / porosity of the Guo-Zhao equilibrium and forcing, 1 outside
// POROUS): P = (xx, yy, zz, xy, xz, yz)
__device__ __forceinline__ void non_equilibrium_moment(const float* g, const float deviation, const float ux,
                                                       const float uy, const float uz, const float ax,
                                                       const float ay, const float az, const float inv_eps, float* P)
{
    float pxx = 0.f, pyy = 0.f, pzz = 0.f, pxy = 0.f, pxz = 0.f, pyz = 0.f;
#pragma unroll
    for (int q = 1; q < 19; ++q) {
        pxx += (float)(LINK_X[q] * LINK_X[q]) * g[q];
        pyy += (float)(LINK_Y[q] * LINK_Y[q]) * g[q];
        pzz += (float)(LINK_Z[q] * LINK_Z[q]) * g[q];
        pxy += (float)(LINK_X[q] * LINK_Y[q]) * g[q];
        pxz += (float)(LINK_X[q] * LINK_Z[q]) * g[q];
        pyz += (float)(LINK_Y[q] * LINK_Z[q]) * g[q];
    }
    const float third = deviation / 3.f;
    P[0] = pxx - third - inv_eps * ux * ux + inv_eps * ax * ux;
    P[1] = pyy - third - inv_eps * uy * uy + inv_eps * ay * uy;
    P[2] = pzz - third - inv_eps * uz * uz + inv_eps * az * uz;
    P[3] = pxy - inv_eps * ux * uy + 0.5f * inv_eps * (ax * uy + ay * ux);
    P[4] = pxz - inv_eps * ux * uz + 0.5f * inv_eps * (ax * uz + az * ux);
    P[5] = pyz - inv_eps * uy * uz + 0.5f * inv_eps * (ay * uz + az * uy);
}

@WALL_LINK@

extern "C" __global__
void lbm3d_trt_step(const float* __restrict__ g_in, float* __restrict__ g_out, const float* __restrict__ vel_in,
                    float* __restrict__ vel_out, float* __restrict__ deviation_out, const bool* __restrict__ fluid,
                    const float* __restrict__ omega_plus, const float* __restrict__ omega_minus,
                    const float* __restrict__ force, const int* __restrict__ face_kind,
                    const float* __restrict__ face_values, const int wx, const int wy, const int wz,
                    const int face_length, const int relaxation_stride, const int force_stride,
                    float* __restrict__ omega_effective, const float* __restrict__ mixing_length_sq,
                    const float* __restrict__ model_params, unsigned int* __restrict__ clamped,
                    const float* __restrict__ porous, const float* __restrict__ phase,
                    const float* __restrict__ phase_derivatives, const int* __restrict__ wall_row,
                    const float* __restrict__ wall_fraction)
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
    const float w[19] = {1.f / 3.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f,
                         1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f,
                         1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f};
    const bool periodic[3] = {face_kind[0] == 4, face_kind[2] == 4, face_kind[4] == 4};
    float wp = omega_plus[n * relaxation_stride];
    float wm = omega_minus[n * relaxation_stride];
#if MULTIPHASE
    // two-phase properties of the clipped phase: density rho = phi + (1 - phi) r (phase 1 = 1), dynamic viscosity
    // linear in phi (tau+ - 1/2 = (phi o1 + (1 - phi) r o2) / rho, o = 3 nu of each phase), magic 3/16 per cell
    const float phase_raw = phase[n];
    const float phase_clipped = fminf(fmaxf(phase_raw, 0.f), 1.f);
    const float density_ratio = model_params[6];
    const float rho = phase_clipped + (1.f - phase_clipped) * density_ratio;
    const float tau_offset = (phase_clipped * model_params[12]
                              + (1.f - phase_clipped) * density_ratio * model_params[13]) / rho;
    wp = 1.f / (0.5f + tau_offset);
    wm = 1.f / (0.5f + 0.1875f / tau_offset);
#endif
#if LOCAL_RELAXATION
    const float face_omega = omega_effective[n];   // the rate of the previous step (pressure faces' shear term)
#else
    const float face_omega = wp;
#endif
#if BOUZIDI
    const int row = wall_row[n];
#endif
    float g[19];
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
                const float bounce = g_in[o * n_cells + n];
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
    float deviation = 0.f, momentum_x = 0.f, momentum_y = 0.f, momentum_z = 0.f;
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
    const float eps = porous[4 * n_cells + n];
#if VISCOSITY_MODEL
    const float drag_scale = (1.f / face_omega - 0.5f) / (1.f / wp - 0.5f);
#else
    const float drag_scale = 1.f;
#endif
    const float drag_x = drag_scale * porous[n];
    const float drag_y = drag_scale * porous[n_cells + n];
    const float drag_z = drag_scale * porous[2 * n_cells + n];
    const float bx = 1.f + 0.5f * drag_x;
    const float by = 1.f + 0.5f * drag_y;
    const float bz = 1.f + 0.5f * drag_z;
    const float half_inertial = 0.5f * porous[3 * n_cells + n];
    const float gx = force[n * force_stride];
    const float gy = force[force_component + n * force_stride];
    const float gz = force[2 * force_component + n * force_stride];
    const float vx = momentum_x + 0.5f * eps * gx;
    const float vy = momentum_y + 0.5f * eps * gy;
    const float vz = momentum_z + 0.5f * eps * gz;
    const float v_norm = sqrtf(vx * vx + vy * vy + vz * vz);
    const float b_mean = (bx + by + bz) / 3.f;
    float speed = 2.f * v_norm / (b_mean + sqrtf(b_mean * b_mean + 4.f * half_inertial * v_norm));
#pragma unroll
    for (int pass = 0; pass < POROUS_NEWTON; ++pass) {
        const float qx = 1.f / (bx + half_inertial * speed);
        const float qy = 1.f / (by + half_inertial * speed);
        const float qz = 1.f / (bz + half_inertial * speed);
        const float wx2 = vx * vx * qx * qx, wy2 = vy * vy * qy * qy, wz2 = vz * vz * qz * qz;
        const float u_norm = sqrtf(wx2 + wy2 + wz2);
        const float slope = u_norm > 0.f ? 1.f + half_inertial * (wx2 * qx + wy2 * qy + wz2 * qz) / u_norm : 1.f;
        speed = fmaxf(speed - (speed - u_norm) / slope, 0.f);
    }
    const float ux = vx / (bx + half_inertial * speed);
    const float uy = vy / (by + half_inertial * speed);
    const float uz = vz / (bz + half_inertial * speed);
    const float inertial_drag = 2.f * half_inertial * speed;
    const float ax = eps * gx - (drag_x + inertial_drag) * ux;
    const float ay = eps * gy - (drag_y + inertial_drag) * uy;
    const float az = eps * gz - (drag_z + inertial_drag) * uz;
    const float inverse_porosity = 1.f / eps;
#elif MULTIPHASE
    // velocity-based phase-field LBM (Fakhari et al. 2017; deviation = p* = p / (rho c_s^2)): force density F = the
    // external force + surface tension mu_phi grad phi + rho g - p* c_s^2 grad rho, mu_phi = 4 beta phi (phi - 1)
    // (phi - 1/2) - kappa lap phi; acceleration F / rho; then the viscous correction F_mu = nu (grad u + grad u^T) .
    // grad rho = -(1 - omega+ / 2)(1 - r) Pi . grad phi from the non-equilibrium moment Pi of u0 = m + F / (2 rho)
    const float dphase_x = phase_derivatives[n];
    const float dphase_y = phase_derivatives[n_cells + n];
    const float dphase_z = phase_derivatives[2 * n_cells + n];
    const float chemical = model_params[7] * phase_raw * (phase_raw - 1.f) * (phase_raw - 0.5f)
                           - model_params[8] * phase_derivatives[3 * n_cells + n];
    const float interface_force = chemical - deviation / 3.f * (1.f - density_ratio);
    const float fx = force[n * force_stride] + interface_force * dphase_x + rho * model_params[9];
    const float fy = force[force_component + n * force_stride] + interface_force * dphase_y + rho * model_params[10];
    const float fz = force[2 * force_component + n * force_stride] + interface_force * dphase_z
                     + rho * model_params[11];
    const float ax0 = fx / rho;
    const float ay0 = fy / rho;
    const float az0 = fz / rho;
    const float ux0 = momentum_x + 0.5f * ax0;
    const float uy0 = momentum_y + 0.5f * ay0;
    const float uz0 = momentum_z + 0.5f * az0;
    float P[6];
    non_equilibrium_moment(g, deviation, ux0, uy0, uz0, ax0, ay0, az0, 1.f, P);
    const float viscous = -(1.f - 0.5f * wp) * (1.f - density_ratio) / rho;
    const float vx = viscous * (P[0] * dphase_x + P[3] * dphase_y + P[4] * dphase_z);
    const float vy = viscous * (P[3] * dphase_x + P[1] * dphase_y + P[5] * dphase_z);
    const float vz = viscous * (P[4] * dphase_x + P[5] * dphase_y + P[2] * dphase_z);
    const float ax = ax0 + vx;
    const float ay = ay0 + vy;
    const float az = az0 + vz;
    const float ux = ux0 + 0.5f * vx;
    const float uy = uy0 + 0.5f * vy;
    const float uz = uz0 + 0.5f * vz;
    const float inverse_porosity = 1.f;
#else
    const float ax = force[n * force_stride];
    const float ay = force[force_component + n * force_stride];
    const float az = force[2 * force_component + n * force_stride];
    const float ux = momentum_x + 0.5f * ax;
    const float uy = momentum_y + 0.5f * ay;
    const float uz = momentum_z + 0.5f * az;
    const float inverse_porosity = 1.f;
#endif
    const float u_squared = ux * ux + uy * uy + uz * uz;
    const float u_dot_force = ux * ax + uy * ay + uz * az;
#if LOCAL_RELAXATION
    {
        // Q = |Pi| of the non-equilibrium second moment
        float P[6];
        non_equilibrium_moment(g, deviation, ux, uy, uz, ax, ay, az, inverse_porosity, P);
        const float pi_norm = sqrtf(P[0] * P[0] + P[1] * P[1] + P[2] * P[2]
                                    + 2.f * (P[3] * P[3] + P[4] * P[4] + P[5] * P[5]));
        float tau = 1.f / wp;
#if TURBULENCE == 3
        // k-epsilon: the lattice eddy viscosity of rans3d.ke_update in the turbulence field
        tau += 3.f * mixing_length_sq[n];
#elif TURBULENCE
        // eddy viscosity l^2 |S|, |S| = 3 Q / (sqrt(2) tau): tau = (tau0 + sqrt(tau0^2 + 18 sqrt(2) l^2 Q)) / 2
        const float length_sq = TURBULENCE == 1 ? model_params[0] : mixing_length_sq[n];
        tau = 0.5f * (tau + sqrtf(tau * tau + 25.455844f * length_sq * pi_norm));
#endif
#if VISCOSITY_MODEL
        {
            // generalized Newtonian nu(|S|), |S| = 3 Q / (sqrt(2) tau), tau = 1/2 + 3 nu: two fixed-point passes from
            // the previous step's tau; nu_base = the material viscosity (power-law cap, Carreau mu0, Bingham mu_p);
            // model_params [3] power-law K / Carreau nu_inf / Bingham yield stress, [4] n, [5] Carreau lambda /
            // Papanastasiou m (lattice units)
            const float nu_base = (tau - 0.5f) / 3.f;
            float tau_guess = 1.f / face_omega;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const float rate = 2.12132034f * pi_norm / tau_guess;
#if VISCOSITY_MODEL == 1
                const float nu = fminf(model_params[3] * powf(fmaxf(rate, 1e-30f), model_params[4] - 1.f), nu_base);
#elif VISCOSITY_MODEL == 2
                const float lr = model_params[5] * rate;
                const float nu = model_params[3] + (nu_base - model_params[3])
                                 * powf(1.f + lr * lr, 0.5f * (model_params[4] - 1.f));
#else
                const float x = model_params[5] * rate;
                const float nu = nu_base + model_params[3] * (x > 1e-6f ? -expm1f(-x) / rate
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
    const float force_scale_plus = 1.f - 0.5f * wp;
    const float force_scale_minus = 1.f - 0.5f * wm;
    g_out[n] = g[0] - wp * (g[0] - w[0] * (deviation - 1.5f * u_squared * inverse_porosity))
               + force_scale_plus * w[0] * (-3.f * u_dot_force * inverse_porosity);
#pragma unroll
    for (int p = 0; p < 9; ++p) {
        const int q = 2 * p + 1;
        const int o = q + 1;
        const float cu = cx[q] * ux + cy[q] * uy + cz[q] * uz;
        const float cf = cx[q] * ax + cy[q] * ay + cz[q] * az;
        const float equilibrium_plus = w[q] * (deviation + 4.5f * cu * cu * inverse_porosity
                                               - 1.5f * u_squared * inverse_porosity);
        const float equilibrium_minus = w[q] * 3.f * cu;
        const float relax_plus = -wp * (0.5f * (g[q] + g[o]) - equilibrium_plus)
                                 + force_scale_plus * w[q] * (9.f * cu * cf - 3.f * u_dot_force) * inverse_porosity;
        const float relax_minus = -wm * (0.5f * (g[q] - g[o]) - equilibrium_minus)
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
def _axis_shape(axis, values):
    """1D values along `axis` as a broadcastable (n, 1, 1) / (1, n, 1) / (1, 1, n) array."""
    shape = [1, 1, 1]
    shape[axis] = values.size
    return values.reshape(shape)


def _neighbour_velocity_host(vel, fluid, kinds, shape, periodic, axis, offset):
    """(velocity (3, *shape), valid bool) of the cell `offset` along `axis` of every window cell, as
    neighbour_velocity: periodic wrap, the mirror image beyond a slip face (normal component negated), invalid outside
    the window or solid."""
    size = shape[axis]
    raw = np.arange(size) + offset
    sign = np.ones(size, dtype=np.float32)
    if periodic[axis]:
        mapped = raw % size
    else:
        mapped = raw.copy()
        low, high = raw < 0, raw >= size
        if kinds[2 * axis] == FACE_SLIP:
            mapped[low] = -1 - raw[low]
            sign[low] = -1.0
        if kinds[2 * axis + 1] == FACE_SLIP:
            mapped[high] = 2 * size - 1 - raw[high]
            sign[high] = -1.0
    inside = (mapped >= 0) & (mapped < size)
    mapped = np.clip(mapped, 0, size - 1)
    taken = np.take(vel, mapped, axis=axis + 1)   # a copy
    taken[axis] *= _axis_shape(axis, sign)
    valid = np.take(fluid, mapped, axis=axis) & _axis_shape(axis, inside)
    return taken, valid


def _face_gradient_host(vel, fluid, kinds, shape, periodic, axis, inward):
    """face_gradient at every window cell: float32 (9, *shape), G[a * 3 + b] = d_a u_b."""
    gradient = np.zeros((9,) + tuple(shape), dtype=np.float32)
    zero = np.float32(0.0)
    for a in _AXES:
        if a == axis:
            continue
        plus, has_plus = _neighbour_velocity_host(vel, fluid, kinds, shape, periodic, a, 1)
        minus, has_minus = _neighbour_velocity_host(vel, fluid, kinds, shape, periodic, a, -1)
        plus2, has_plus2 = _neighbour_velocity_host(vel, fluid, kinds, shape, periodic, a, 2)
        minus2, has_minus2 = _neighbour_velocity_host(vel, fluid, kinds, shape, periodic, a, -2)
        gradient[3 * a:3 * a + 3] = np.select(
            [has_plus & has_minus, has_plus & has_plus2, has_plus, has_minus & has_minus2, has_minus],
            [np.float32(0.5) * (plus - minus), np.float32(0.5) * (np.float32(-3.0) * vel + np.float32(4.0) * plus - plus2),
             plus - vel, np.float32(0.5) * (np.float32(3.0) * vel - np.float32(4.0) * minus + minus2), vel - minus],
            zero)
    inner, has_inner = _neighbour_velocity_host(vel, fluid, kinds, shape, periodic, axis, inward)
    gradient[3 * axis:3 * axis + 3] = np.where(has_inner, np.float32(inward) * (inner - vel), zero)
    t1, t2 = (a for a in _AXES if a != axis)
    gradient[4 * axis] = -(gradient[4 * t1] + gradient[4 * t2])
    return gradient


def _rolled(array, shift, first_axis=0):
    """array[..., r - shift] at every window cell r (periodic wrap; callers mask the cells whose source is outside)."""
    axes = tuple(first_axis + a for a in _AXES if shift[a])
    if not axes:
        return array
    return np.roll(array, tuple(int(shift[a]) for a in _AXES if shift[a]), axis=axes)


def _inside_after(shift, shape, periodic):
    """bool broadcastable mask: the cell r - shift lies inside the window (periodic axes wrap)."""
    inside = np.ones((1, 1, 1), dtype=bool)
    for a in _AXES:
        if shift[a] and not periodic[a]:
            source = np.arange(shape[a]) - shift[a]
            inside = inside & _axis_shape(a, (source >= 0) & (source < shape[a]))
    return inside


def _face_values_view(face_values, face, shape):
    """(N_FACE_VALUES, ...) face values of `face` broadcastable over the window (positions as the kernel)."""
    wx, wy, wz = shape
    axis = face // 2
    values = face_values[face]
    if axis == 0:
        return values[:, :wy * wz].reshape(N_FACE_VALUES, 1, wy, wz)
    if axis == 1:
        return values[:, :wx * wz].reshape(N_FACE_VALUES, wx, 1, wz)
    return values[:, :wx * wy].reshape(N_FACE_VALUES, wx, wy, 1)


def _face_links_host(q, g_in, vel, fluid, kinds, face_values, omega_plus, shape, periodic, crossed_axes, gradients):
    """face_link of direction q at every window cell (valid where a link from outside arrives)."""
    link = DIRECTIONS_3D[q]
    weight = np.float32(WEIGHTS_3D[q])
    best_face = np.full(shape, -1, dtype=np.int8)
    best_rank = np.full(shape, 1000, dtype=np.int16)
    crossed = np.zeros(shape, dtype=np.int8)
    for a in _AXES:
        if crossed_axes[a] is None:
            continue
        mask = np.broadcast_to(crossed_axes[a], shape)
        face = 2 * a + (0 if link[a] > 0 else 1)
        rank = _FACE_RANK_TABLE[kinds[face]]
        take = mask & (rank < best_rank)
        best_face[take] = face
        best_rank[take] = rank
        crossed += mask
    bounce = g_in[OPPOSITE_3D[q]]
    result = np.zeros(shape, dtype=np.float32)
    for face in sorted(set(np.unique(best_face).tolist()) - {-1}):
        selected = best_face == face
        axis = face // 2
        kind = kinds[face]
        if kind == FACE_SLIP:
            tangential = link.copy()
            tangential[axis] = 0
            mirror_fluid = _rolled(fluid, tangential)
            value = np.where((crossed == 1) & mirror_fluid, _rolled(g_in[MIRROR_3D[axis][q]], tangential), bounce)
        elif kind == FACE_PRESSURE:
            inward = 1 if face % 2 == 0 else -1
            if face not in gradients:
                gradients[face] = _face_gradient_host(vel, fluid, kinds, shape, periodic, axis, inward)
            gradient = gradients[face]
            for t in _AXES:
                if t == axis or link[t] == 0:
                    continue
                side_shift = np.zeros(3, dtype=np.int64)
                side_shift[t] = link[t]
                side_valid = _inside_after(side_shift, shape, periodic) & _rolled(fluid, side_shift)
                gradient = np.where(side_valid, np.float32(0.5) * (gradient + _rolled(gradient, side_shift, 1)),
                                    gradient)
            ux, uy, uz = vel
            cu = float(link[0]) * ux + float(link[1]) * uy + float(link[2]) * uz
            shear = sum(np.float32(link[a] * link[b]) * gradient[3 * a + b] for a in _AXES for b in _AXES)
            deviation = _face_values_view(face_values, face, shape)[3]
            value = (-bounce + np.float32(2.0) * weight * (deviation + np.float32(4.5) * cu * cu
                                                           - np.float32(1.5) * (ux * ux + uy * uy + uz * uz))
                     - np.float32(6.0) * (np.float32(1.0) / omega_plus - np.float32(0.5)) * weight * shear)
        else:
            values = _face_values_view(face_values, face, shape)
            cu = float(link[0]) * values[0] + float(link[1]) * values[1] + float(link[2]) * values[2]
            value = bounce + np.float32(6.0) * weight * cu
        result = np.where(selected, value, result)
    return result


_HALF = np.float32(0.5)
_ONE = np.float32(1.0)
_TWO = np.float32(2.0)


def _bouzidi_host(q, g_in, fluid, delta, bounce, shape, periodic):
    """bouzidi_value of direction q at every window cell (delta: the cells' wall fractions of q, HALF = bounce)."""
    link = DIRECTIONS_3D[q]
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        far = (_HALF / delta) * bounce + (_ONE - _HALF / delta) * g_in[q]
        upstream = _rolled(fluid, -link) & _inside_after(-link, shape, periodic)   # fluid cell n + c_q in the window
        near = np.where(upstream, _TWO * delta * bounce + (_ONE - _TWO * delta) * _rolled(g_in[OPPOSITE_3D[q]], -link),
                        bounce)
    return np.where(delta >= _HALF, far, near)


def _cell_fractions_host(wall_row, wall_fraction, shape):
    """(*shape, 18) wall fractions per window cell: the rows' fractions, HALF on cells without a row."""
    rows = wall_row.reshape(shape)
    table = wall_fraction.reshape(-1, N_DIRECTIONS_3D - 1)
    return np.where((rows >= 0)[..., None], table[np.maximum(rows, 0)], _HALF).astype(np.float32)


def _pull_host(g_in, vel, fluid, kinds, face_values, omega_plus, shape, periodic, fractions=None):
    """Gathered populations g (19, *shape) of the step (pull with halfway bounce-back, or the Bouzidi links of the
    (*shape, 18) cell fractions, and the face rules)."""
    gathered = np.empty_like(g_in)
    gradients = {}
    for q in range(N_DIRECTIONS_3D):
        link = DIRECTIONS_3D[q]
        crossed_axes = []
        for a in _AXES:
            if link[a] == 0 or periodic[a]:
                crossed_axes.append(None)
                continue
            source = np.arange(shape[a]) - link[a]
            outside = (source < 0) | (source >= shape[a])
            crossed_axes.append(_axis_shape(a, outside) if outside.any() else None)
        wall = g_in[OPPOSITE_3D[q]]
        if fractions is not None and q:
            wall = _bouzidi_host(q, g_in, fluid, fractions[..., q - 1], wall, shape, periodic)
        pulled = np.where(_rolled(fluid, link), _rolled(g_in[q], link), wall)
        if any(mask is not None for mask in crossed_axes):
            outside = np.zeros(shape, dtype=bool)
            for mask in crossed_axes:
                if mask is not None:
                    outside = outside | mask
            pulled = np.where(outside, _face_links_host(q, g_in, vel, fluid, kinds, face_values, omega_plus, shape,
                                                        periodic, crossed_axes, gradients), pulled)
        gathered[q] = pulled
    return gathered


def _macros_host(gathered, force):
    """(density deviation, lattice velocity (ux, uy, uz)) of the gathered populations: u = sum c g + a / 2."""
    deviation, momentum = _moments_host(gathered)
    half = np.float32(0.5)
    return deviation, tuple(momentum[a] + half * force[a] for a in _AXES)


def _moments_host(gathered):
    """(density deviation, momentum sum c g (3 arrays)) of the gathered populations."""
    deviation = gathered.sum(axis=0, dtype=np.float32)
    momentum = [sum(np.float32(DIRECTIONS_3D[q, a]) * gathered[q] for q in range(1, N_DIRECTIONS_3D)
                    if DIRECTIONS_3D[q, a]) for a in _AXES]
    return deviation, momentum


def porous_macros_host(gathered, force, porous, shape, drag_scale=None):
    """(deviation, velocity, total force, 1 / porosity) of the POROUS kernel branch (Guo-Zhao, diagonal permeability):
    v = m + eps G / 2, u_a = v_a / (b_a + c s) with s = |u| (closed form of the mean b, then POROUS_NEWTON_PASSES Newton
    passes), a_a = eps G_a - (D_a + E s) u_a; porous = (D_x, D_y, D_z, E, eps) per cell; drag_scale: the viscosity
    model's nu_eff / nu_base per cell (None = 1)."""
    deviation, momentum = _moments_host(gathered)
    porous = porous.reshape((N_POROUS_VALUES,) + tuple(shape))
    one, half, two = np.float32(1.0), np.float32(0.5), np.float32(2.0)
    drag = [porous[a] if drag_scale is None else drag_scale * porous[a] for a in _AXES]
    b = [one + half * drag[a] for a in _AXES]
    half_inertial = half * porous[3]
    eps = porous[4]
    v = [momentum[a] + half * eps * force[a] for a in _AXES]
    v_norm = np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    b_mean = (b[0] + b[1] + b[2]) / np.float32(3.0)
    speed = two * v_norm / (b_mean + np.sqrt(b_mean * b_mean + np.float32(4.0) * half_inertial * v_norm))
    for _ in range(POROUS_NEWTON_PASSES):
        q = [one / (b[a] + half_inertial * speed) for a in _AXES]
        w2 = [v[a] * v[a] * q[a] * q[a] for a in _AXES]
        u_norm = np.sqrt(w2[0] + w2[1] + w2[2])
        with np.errstate(divide='ignore', invalid='ignore'):
            slope = np.where(u_norm > 0.0, one + half_inertial * (w2[0] * q[0] + w2[1] * q[1] + w2[2] * q[2])
                             / u_norm, one)
        speed = np.maximum(speed - (speed - u_norm) / slope, np.float32(0.0))
    velocity = tuple(v[a] / (b[a] + half_inertial * speed) for a in _AXES)
    inertial_drag = two * half_inertial * speed
    total = tuple(eps * force[a] - (drag[a] + inertial_drag) * velocity[a] for a in _AXES)
    return deviation, velocity, total, one / eps


def non_equilibrium_host(gathered, deviation, velocity, force, inverse_porosity=np.float32(1.0)):
    """(xx, yy, zz, xy, xz, yz) of the Guo-corrected non-equilibrium second moment Pi = sum c c g - dev/3 I - (u u -
    (a u + u a) / 2) / eps (the kernel's non_equilibrium_moment)."""
    inv = inverse_porosity
    third = deviation / np.float32(3.0)
    half = np.float32(0.5)
    moments = []
    for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        moment = sum(np.float32(DIRECTIONS_3D[q, a] * DIRECTIONS_3D[q, b]) * gathered[q]
                     for q in range(1, N_DIRECTIONS_3D) if DIRECTIONS_3D[q, a] * DIRECTIONS_3D[q, b])
        if a == b:
            moment = moment - third - inv * velocity[a] * velocity[a] + inv * force[a] * velocity[a]
        else:
            moment = (moment - inv * velocity[a] * velocity[b]
                      + half * inv * (force[a] * velocity[b] + force[b] * velocity[a]))
        moments.append(moment)
    return moments


def strain_norm_host(gathered, deviation, velocity, force, inverse_porosity=np.float32(1.0)):
    """Q = |Pi| of the non-equilibrium second moment (the kernel's LOCAL_RELAXATION block)."""
    p = non_equilibrium_host(gathered, deviation, velocity, force, inverse_porosity)
    return np.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]
                   + np.float32(2.0) * (p[3] * p[3] + p[4] * p[4] + p[5] * p[5]))


def multiphase_rates_host(phase, model_params):
    """(clipped phase, lattice density rho, omega+, omega-) per cell of the kernel's MULTIPHASE block."""
    one, half = np.float32(1.0), np.float32(0.5)
    clipped = np.clip(phase, np.float32(0.0), one)
    ratio = model_params[6]
    rho = clipped + (one - clipped) * ratio
    offset = (clipped * model_params[12] + (one - clipped) * ratio * model_params[13]) / rho
    return clipped, rho, one / (half + offset), one / (half + np.float32(0.1875) / offset)


def multiphase_macros_host(gathered, force, phase, derivatives, rho, omega_plus, model_params):
    """(deviation, velocity, total acceleration) of the MULTIPHASE kernel branch (velocity-based phase-field LBM):
    interface, gravity and pressure-gradient forces over rho, then the viscous correction of the density gradient."""
    deviation, momentum = _moments_host(gathered)
    one, half = np.float32(1.0), np.float32(0.5)
    ratio = model_params[6]
    gradient = derivatives[:3]
    chemical = (model_params[7] * phase * (phase - one) * (phase - half) - model_params[8] * derivatives[3])
    interface_force = chemical - deviation / np.float32(3.0) * (one - ratio)
    accel0 = tuple((force[a] + interface_force * gradient[a] + rho * model_params[9 + a]) / rho for a in _AXES)
    velocity0 = tuple(momentum[a] + half * accel0[a] for a in _AXES)
    p = non_equilibrium_host(gathered, deviation, velocity0, accel0)
    viscous = -(one - half * omega_plus) * (one - ratio) / rho
    rows = ((p[0], p[3], p[4]), (p[3], p[1], p[5]), (p[4], p[5], p[2]))
    correction = tuple(viscous * (row[0] * gradient[0] + row[1] * gradient[1] + row[2] * gradient[2]) for row in rows)
    accel = tuple(accel0[a] + correction[a] for a in _AXES)
    velocity = tuple(velocity0[a] + half * correction[a] for a in _AXES)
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
    return nu_base + model_params[3] * regularised.astype(np.float32)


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
            rate = np.float32(2.12132034) * pi_norm / tau_guess
            tau_guess = np.float32(0.5) + np.float32(3.0) * _model_viscosity_host(viscosity_model, rate, nu_base,
                                                                                  model_params)
        tau = tau_guess
    low, high = model_params[1], model_params[2]
    clamped[0] += int(np.count_nonzero(fluid & ((tau < low) | (tau > high))))
    tau = np.minimum(np.maximum(tau, low), high)
    return np.float32(1.0) / tau, np.float32(1.0) / (np.float32(0.5) + np.float32(0.1875) / (tau - np.float32(0.5)))


def _collide_host(gathered, deviation, velocity, force, omega_plus, omega_minus, inverse_porosity=np.float32(1.0)):
    """Post-collision populations (19, *shape) of the TRT collision with Guo forcing (the kernel's arithmetic;
    inverse_porosity: the POROUS branch's 1 / eps on the second-order terms)."""
    ux, uy, uz = velocity
    ax, ay, az = force
    half = np.float32(0.5)
    u_squared = ux * ux + uy * uy + uz * uz
    u_dot_force = ux * ax + uy * ay + uz * az
    scale_plus = np.float32(1.0) - half * omega_plus
    scale_minus = np.float32(1.0) - half * omega_minus
    out = np.empty_like(gathered)
    w0 = np.float32(WEIGHTS_3D[0])
    out[0] = (gathered[0] - omega_plus * (gathered[0] - w0 * (deviation - np.float32(1.5) * u_squared
                                                                * inverse_porosity))
              + scale_plus * w0 * (np.float32(-3.0) * u_dot_force * inverse_porosity))
    for q in PAIR_FIRST_3D:
        o = q + 1
        cx, cy, cz = (float(value) for value in DIRECTIONS_3D[q])
        weight = np.float32(WEIGHTS_3D[q])
        cu = cx * ux + cy * uy + cz * uz
        cf = cx * ax + cy * ay + cz * az
        equilibrium_plus = weight * (deviation + np.float32(4.5) * cu * cu * inverse_porosity
                                     - np.float32(1.5) * u_squared * inverse_porosity)
        equilibrium_minus = weight * np.float32(3.0) * cu
        relax_plus = (-omega_plus * (half * (gathered[q] + gathered[o]) - equilibrium_plus)
                      + scale_plus * weight * (np.float32(9.0) * cu * cf - np.float32(3.0) * u_dot_force)
                      * inverse_porosity)
        relax_minus = (-omega_minus * (half * (gathered[q] - gathered[o]) - equilibrium_minus)
                       + scale_minus * weight * np.float32(3.0) * cf)
        out[q] = gathered[q] + relax_plus + relax_minus
        out[o] = gathered[o] + relax_plus - relax_minus
    return out


def _strided(array, stride, shape):
    """Per-cell array (stride 1) or its element 0 broadcast (stride 0)."""
    return array.reshape(shape) if int(stride) else array.reshape(-1)[0]


def _force_host(force, force_stride, shape):
    if int(force_stride):
        return tuple(force.reshape((3,) + tuple(shape)))
    flat = force.reshape(-1)
    return flat[0], flat[1], flat[2]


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
        kinds = [int(value) for value in face_kind]
        periodic = tuple(kinds[2 * a] == FACE_PERIODIC for a in _AXES)
        g_in = g_in.reshape((N_DIRECTIONS_3D,) + shape)
        vel = vel_in.reshape((3,) + shape)
        fluid = fluid.reshape(shape)
        values = face_values.reshape(6, N_FACE_VALUES, int(face_length))
        wp = _strided(omega_plus, relaxation_stride, shape)
        wm = _strided(omega_minus, relaxation_stride, shape)
        if multiphase:
            phase_raw = phase.reshape(shape)
            _, rho, wp, wm = multiphase_rates_host(phase_raw, model_params)
        effective = omega_effective.reshape(shape) if local else None
        fractions = _cell_fractions_host(wall_row, wall_fraction, shape) if bouzidi else None
        gathered = _pull_host(g_in, vel, fluid, kinds, values, effective if local else wp, shape, periodic,
                              fractions)
        del fractions
        force_values = _force_host(force, force_stride, shape)
        inverse_porosity = np.float32(1.0)
        if porous_media:
            drag_scale = None
            if viscosity_model:
                with np.errstate(divide='ignore', invalid='ignore'):
                    drag_scale = ((np.float32(1.0) / effective - np.float32(0.5))
                                  / (np.float32(1.0) / wp - np.float32(0.5)))
            deviation, velocity, force_values, inverse_porosity = porous_macros_host(gathered, force_values, porous,
                                                                                     shape, drag_scale)
        elif multiphase:
            deviation, velocity, force_values = multiphase_macros_host(
                gathered, force_values, phase_raw, phase_derivatives.reshape((4,) + shape), rho, wp, model_params)
        else:
            deviation, velocity = _macros_host(gathered, force_values)
        if local:
            pi_norm = strain_norm_host(gathered, deviation, velocity, force_values, inverse_porosity)
            wp, wm = _local_rates_host(turbulence, viscosity_model, wp, effective, pi_norm,
                                       mixing_length_sq.reshape(shape) if turbulence in (2, 3) else None, model_params,
                                       clamped, fluid)
            np.copyto(effective, wp, where=fluid)
        out = _collide_host(gathered, deviation, velocity, force_values, wp, wm, inverse_porosity)
        g_out = g_out.reshape((N_DIRECTIONS_3D,) + shape)
        vel_out = vel_out.reshape((3,) + shape)
        np.copyto(g_out, out, where=fluid)
        for component, value in zip(vel_out, velocity):
            np.copyto(component, value, where=fluid)
        np.copyto(deviation_out.reshape(shape), deviation, where=fluid)
    return lbm3d_trt_step_host


_STEP_KERNELS_3D = {}


def step_kernel_3d(turbulence=0, viscosity_model=0, porous_media=0, multiphase=0, bouzidi=0):
    """lbm3d_trt_step twin (RawKernel + numpy twin) of a turbulence closure (0 none, 1 Smagorinsky LES with l^2 =
    model_params[0], 2 mixing length with the per-cell l^2, 3 k-epsilon with the per-cell lattice nu_t in the same
    argument) or a generalized Newtonian viscosity (0 Newtonian, 1 power
    law, 2 Carreau, 3 Bingham-Papanastasiou; not both), or porous media (porous_media 1: the per-cell (D_x, D_y,
    D_z, E, eps) of the porous argument; with Smagorinsky / mixing length (eddy viscosity in the Brinkman stress only)
    or a viscosity model (Darcy drag x nu_eff / nu_base of the previous step), not k-epsilon), or a two-phase field
    (multiphase 1: the phase and its derivatives (d/dx, d/dy, d/dz, lap) of the last two arguments,
    model_params[6:14]; no local relaxation, no porous media). bouzidi 1: interpolated wall links of the wall_row / wall_fraction arguments (any variant; else they are
    never read). Built and registered on first use."""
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
        _STEP_KERNELS_3D[key] = raw_twin(name, cp.RawKernel(defines + _STEP_SOURCE, 'lbm3d_trt_step'),
                                         _step_host(*key))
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
void lbm3d_wall_force(const float* __restrict__ g_in, const bool* __restrict__ fluid,
                      const int* __restrict__ face_kind, const int* __restrict__ wall_cells,
                      const float* __restrict__ wall_fraction, const float* __restrict__ mass_density,
                      const int n_rows, const int wx, const int wy, const int wz, float* __restrict__ out)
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
    float fx = 0.f, fy = 0.f, fz = 0.f;
    for (int q = 1; q < 19; ++q) {
        int si = i - LINK_X[q], sj = j - LINK_Y[q], sk = k - LINK_Z[q];
        if (periodic_x) si = wrap_once(si, wx);
        if (periodic_y) sj = wrap_once(sj, wy);
        if (periodic_z) sk = wrap_once(sk, wz);
        if (si < 0 || si >= wx || sj < 0 || sj >= wy || sk < 0 || sk >= wz) continue;
        if (fluid[(si * wy + sj) * wz + sk]) continue;
        const float bounce = g_in[LINK_OPPOSITE[q] * n_cells + n];
        const float total = bounce + bouzidi_value(g_in, fluid, wall_fraction[r * 18 + q - 1], q, i, j, k, n, wx, wy,
                                                   wz, periodic_x, periodic_y, periodic_z, bounce);
        fx -= LINK_X[q] * total;
        fy -= LINK_Y[q] * total;
        fz -= LINK_Z[q] * total;
    }
    const float density = mass_density[n];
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
    sums = np.zeros((3, n_rows), dtype=np.float32)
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


wall_force_3d = raw_twin('fluid.lbm3d_wall_force', cp.RawKernel(_WALL_FORCE_SOURCE, 'lbm3d_wall_force'),
                         _wall_force_host)

# Lattice -> SI on the window (outputs: window views of the full-grid fields): u = u_lat dx/dt, pressure = (rho - 1)
# c_s^2 rho_SI (dx/dt)^2 (pressure_scale = (dx/dt)^2 / 3), all 0 in solid cells.
_to_physical_3d_gpu = cp.ElementwiseKernel(
    'float32 lattice_x, float32 lattice_y, float32 lattice_z, float32 deviation, bool fluid, float32 mass_density, '
    'float32 velocity_scale, float32 pressure_scale',
    'float32 velocity_x, float32 velocity_y, float32 velocity_z, float32 speed, float32 pressure',
    '''
    if (fluid) {
        velocity_x = lattice_x * velocity_scale;
        velocity_y = lattice_y * velocity_scale;
        velocity_z = lattice_z * velocity_scale;
        speed = sqrtf(velocity_x * velocity_x + velocity_y * velocity_y + velocity_z * velocity_z);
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

# Steady / health check of FluidPhysics3D in one pass: maxima (uint32 bits of non-negative float32: their order is the
# float order, NaN above inf) = (max |u_c - saved_c| over the three components, max u^2), then saved = velocity
# (velocity, saved: (3, n_cells) contiguous; saved may be the velocity itself: change 0); maxima zero before the launch.
_VELOCITY_CHECK_SOURCE = r'''
__device__ __forceinline__ unsigned int larger_bits(const unsigned int a, const unsigned int b) { return a > b ? a : b; }

extern "C" __global__
void lattice3d_velocity_check(const float* velocity, float* saved, unsigned int* __restrict__ maxima, const int n_cells)
{
    unsigned int change = 0u, speed_squared = 0u;
    for (int cell = blockIdx.x * blockDim.x + threadIdx.x; cell < n_cells; cell += gridDim.x * blockDim.x) {
        float u_squared = 0.f;
        for (int c = 0; c < 3; ++c) {
            const float value = velocity[c * n_cells + cell];
            change = larger_bits(change, __float_as_uint(fabsf(value - saved[c * n_cells + cell])));
            u_squared += value * value;
            saved[c * n_cells + cell] = value;
        }
        speed_squared = larger_bits(speed_squared, __float_as_uint(fabsf(u_squared)));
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
    values = maxima.view(np.float32)
    values[0] = np.abs(velocity - saved).max()
    values[1] = np.abs((velocity * velocity).sum(axis=0)).max()
    saved[...] = velocity


velocity_check_3d = raw_twin('fluid.lattice3d_velocity_check',
                             cp.RawKernel(_VELOCITY_CHECK_SOURCE, 'lattice3d_velocity_check'), _velocity_check_host)


def equilibrium_directions_3d(deviation, velocity):
    """Shifted He-Luo equilibrium g_q = w_q (rho - 1 + 3 c.u + 4.5 (c.u)^2 - 1.5 u^2) one direction at a time:
    yields (q, g_q) of the window shape (velocity (3, *shape)); the caller stores each before the next."""
    ux, uy, uz = velocity
    u_squared = ux * ux + uy * uy + uz * uz
    for q in range(N_DIRECTIONS_3D):
        cx, cy, cz = (float(value) for value in DIRECTIONS_3D[q])
        cu = cx * ux + cy * uy + cz * uz
        yield q, float(WEIGHTS_3D[q]) * (deviation + 3.0 * cu + 4.5 * cu * cu - 1.5 * u_squared)


