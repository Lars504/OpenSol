"""D3Q19 lattice-Boltzmann kernels of FluidPhysics3D (fluid_flow_3d): TRT collision (magic parameter 3/16), He-Luo
incompressible equilibrium on shifted populations g = f - w, Guo forcing, pull streaming with the face rules fused in;
every kernel a core.kernels twin (numpy twin of the same call on the cpu backend; no numba twin). The step compiles per
local-relaxation model: turbulence closures (Smagorinsky, mixing length) or generalized Newtonian viscosities; and per
porous media (POROUS: the Guo-Zhao generalized model with per-cell porosity, Darcy and Forchheimer drag)."""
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
# Same arithmetic as the numpy twin _step_host (a change here changes it in one edit).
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

__device__ __forceinline__ int wrap_once(const int index, const int size)
{
    return index < 0 ? index + size : (index >= size ? index - size : index);
}

extern "C" __global__
void lbm3d_trt_step(const float* __restrict__ g_in, float* __restrict__ g_out, const float* __restrict__ vel_in,
                    float* __restrict__ vel_out, float* __restrict__ deviation_out, const bool* __restrict__ fluid,
                    const float* __restrict__ omega_plus, const float* __restrict__ omega_minus,
                    const float* __restrict__ force, const int* __restrict__ face_kind,
                    const float* __restrict__ face_values, const int wx, const int wy, const int wz,
                    const int face_length, const int relaxation_stride, const int force_stride,
                    float* __restrict__ omega_effective, const float* __restrict__ mixing_length_sq,
                    const float* __restrict__ model_params, unsigned int* __restrict__ clamped,
                    const float* __restrict__ porous)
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
#if LOCAL_RELAXATION
    const float face_omega = omega_effective[n];   // the rate of the previous step (pressure faces' shear term)
#else
    const float face_omega = wp;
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
            g[q] = fluid[s] ? g_in[q * n_cells + s] : g_in[o * n_cells + n];   // halfway bounce-back off solids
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
    // Guo-Zhao generalized LBM (porosity eps, drag D = eps nu / K, Forchheimer E = eps F / sqrt(K), lattice units;
    // eps = 1, D = E = 0 outside porous regions): v = m + eps G / 2, u = v / (c0 + sqrt(c0^2 + c1 |v|)), c0 = (1 +
    // D / 2) / 2, c1 = E / 2 (the drag implicit in u), total force a = eps G - (D + E |u|) u, 1/eps in the
    // second-order equilibrium and forcing terms
    const float eps = porous[2 * n_cells + n];
    const float drag = porous[n];
    const float inertial = porous[n_cells + n];
    const float gx = force[n * force_stride];
    const float gy = force[force_component + n * force_stride];
    const float gz = force[2 * force_component + n * force_stride];
    const float vx = momentum_x + 0.5f * eps * gx;
    const float vy = momentum_y + 0.5f * eps * gy;
    const float vz = momentum_z + 0.5f * eps * gz;
    const float c0 = 0.5f * (1.f + 0.5f * drag);
    const float v_norm = sqrtf(vx * vx + vy * vy + vz * vz);
    const float factor = 1.f / (c0 + sqrtf(c0 * c0 + 0.5f * inertial * v_norm));
    const float ux = vx * factor;
    const float uy = vy * factor;
    const float uz = vz * factor;
    const float resistance = drag + inertial * v_norm * factor;
    const float ax = eps * gx - resistance * ux;
    const float ay = eps * gy - resistance * uy;
    const float az = eps * gz - resistance * uz;
    const float inverse_porosity = 1.f / eps;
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
        // non-equilibrium second moment with the Guo correction: Pi = sum c c g - dev/3 I - u u + (a u + u a) / 2 =
        // -2 tau S / 3 (rho0 = 1, c_s^2 = 1/3); Q = |Pi|
        float pxx = 0.f, pyy = 0.f, pzz = 0.f, pxy = 0.f, pxz = 0.f, pyz = 0.f;
#pragma unroll
        for (int q = 1; q < 19; ++q) {
            pxx += (float)(cx[q] * cx[q]) * g[q];
            pyy += (float)(cy[q] * cy[q]) * g[q];
            pzz += (float)(cz[q] * cz[q]) * g[q];
            pxy += (float)(cx[q] * cy[q]) * g[q];
            pxz += (float)(cx[q] * cz[q]) * g[q];
            pyz += (float)(cy[q] * cz[q]) * g[q];
        }
        const float third = deviation / 3.f;
        pxx += -third - ux * ux + ax * ux;
        pyy += -third - uy * uy + ay * uy;
        pzz += -third - uz * uz + az * uz;
        pxy += -ux * uy + 0.5f * (ax * uy + ay * ux);
        pxz += -ux * uz + 0.5f * (ax * uz + az * ux);
        pyz += -uy * uz + 0.5f * (ay * uz + az * uy);
        const float pi_norm = sqrtf(pxx * pxx + pyy * pyy + pzz * pzz + 2.f * (pxy * pxy + pxz * pxz + pyz * pyz));
        float tau = 1.f / wp;
#if TURBULENCE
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
'''.replace('@TABLES@', _TABLES)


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


def _pull_host(g_in, vel, fluid, kinds, face_values, omega_plus, shape, periodic):
    """Gathered populations g (19, *shape) of the step (pull with halfway bounce-back and the face rules)."""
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
        pulled = np.where(_rolled(fluid, link), _rolled(g_in[q], link), g_in[OPPOSITE_3D[q]])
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


def porous_macros_host(gathered, force, porous, shape):
    """(deviation, velocity, total force, 1 / porosity) of the POROUS kernel branch (Guo-Zhao): v = m + eps G / 2, u =
    v / (c0 + sqrt(c0^2 + c1 |v|)), a = eps G - (D + E |u|) u; porous = (D, E, eps) per cell."""
    deviation, momentum = _moments_host(gathered)
    drag, inertial, eps = (values.reshape(shape) for values in porous.reshape((3, -1)))
    half = np.float32(0.5)
    v = [momentum[a] + half * eps * force[a] for a in _AXES]
    c0 = half * (np.float32(1.0) + half * drag)
    v_norm = np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    factor = np.float32(1.0) / (c0 + np.sqrt(c0 * c0 + half * inertial * v_norm))
    velocity = tuple(component * factor for component in v)
    resistance = drag + inertial * v_norm * factor
    total = tuple(eps * force[a] - resistance * velocity[a] for a in _AXES)
    return deviation, velocity, total, np.float32(1.0) / eps


def strain_norm_host(gathered, deviation, velocity, force):
    """Q = |Pi| of the Guo-corrected non-equilibrium second moment Pi = sum c c g - dev/3 I - u u + (a u + u a) / 2
    (the kernel's LOCAL_RELAXATION block)."""
    third = deviation / np.float32(3.0)
    half = np.float32(0.5)
    norm_squared = 0.0
    for a in _AXES:
        for b in _AXES[a:]:
            moment = sum(np.float32(DIRECTIONS_3D[q, a] * DIRECTIONS_3D[q, b]) * gathered[q]
                         for q in range(1, N_DIRECTIONS_3D) if DIRECTIONS_3D[q, a] * DIRECTIONS_3D[q, b])
            if a == b:
                moment = moment - third - velocity[a] * velocity[a] + force[a] * velocity[a]
                norm_squared = norm_squared + moment * moment
            else:
                moment = moment - velocity[a] * velocity[b] + half * (force[a] * velocity[b] + force[b] * velocity[a])
                norm_squared = norm_squared + np.float32(2.0) * moment * moment
    return np.sqrt(norm_squared)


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
    if turbulence:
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


def _step_host(turbulence, viscosity_model, porous_media=0):
    """numpy twin of lbm3d_trt_step compiled with TURBULENCE = turbulence (0 none, 1 Smagorinsky, 2 mixing length),
    VISCOSITY_MODEL = viscosity_model (0 Newtonian, 1 power law, 2 Carreau, 3 Bingham-Papanastasiou) and POROUS =
    porous_media (0 / 1)."""
    local = bool(turbulence or viscosity_model)

    def lbm3d_trt_step_host(g_in, g_out, vel_in, vel_out, deviation_out, fluid, omega_plus, omega_minus, force,
                            face_kind, face_values, wx, wy, wz, face_length, relaxation_stride, force_stride,
                            omega_effective, mixing_length_sq, model_params, clamped, porous):
        shape = (int(wx), int(wy), int(wz))
        kinds = [int(value) for value in face_kind]
        periodic = tuple(kinds[2 * a] == FACE_PERIODIC for a in _AXES)
        g_in = g_in.reshape((N_DIRECTIONS_3D,) + shape)
        vel = vel_in.reshape((3,) + shape)
        fluid = fluid.reshape(shape)
        values = face_values.reshape(6, N_FACE_VALUES, int(face_length))
        wp = _strided(omega_plus, relaxation_stride, shape)
        wm = _strided(omega_minus, relaxation_stride, shape)
        effective = omega_effective.reshape(shape) if local else None
        gathered = _pull_host(g_in, vel, fluid, kinds, values, effective if local else wp, shape, periodic)
        force_values = _force_host(force, force_stride, shape)
        inverse_porosity = np.float32(1.0)
        if porous_media:
            deviation, velocity, force_values, inverse_porosity = porous_macros_host(gathered, force_values, porous,
                                                                                     shape)
        else:
            deviation, velocity = _macros_host(gathered, force_values)
        if local:
            pi_norm = strain_norm_host(gathered, deviation, velocity, force_values)
            wp, wm = _local_rates_host(turbulence, viscosity_model, wp, effective, pi_norm,
                                       mixing_length_sq.reshape(shape) if turbulence == 2 else None, model_params,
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


def step_kernel_3d(turbulence=0, viscosity_model=0, porous_media=0):
    """lbm3d_trt_step twin (RawKernel + numpy twin) of a turbulence closure (0 none, 1 Smagorinsky LES with l^2 =
    model_params[0], 2 mixing length with the per-cell l^2) or a generalized Newtonian viscosity (0 Newtonian, 1 power
    law, 2 Carreau, 3 Bingham-Papanastasiou; not both), or porous media (porous_media 1: the per-cell (D, E, eps) of
    the last argument; no local relaxation with it), built and registered on first use."""
    key = (int(turbulence), int(viscosity_model), int(bool(porous_media)))
    if key[0] and key[1]:
        raise ValueError(f'a step kernel takes a turbulence closure or a viscosity model, not both: got {key}')
    if key[2] and (key[0] or key[1]):
        raise ValueError(f'a porous step kernel takes no turbulence closure or viscosity model: got {key}')
    if key not in _STEP_KERNELS_3D:
        defines = (f'#define TURBULENCE {key[0]}\n#define VISCOSITY_MODEL {key[1]}\n'
                   f'#define LOCAL_RELAXATION {int(bool(key[0] or key[1]))}\n#define POROUS {key[2]}\n')
        name = f'fluid.lbm3d_trt_step_t{key[0]}_v{key[1]}' + ('_p1' if key[2] else '')
        _STEP_KERNELS_3D[key] = raw_twin(name, cp.RawKernel(defines + _STEP_SOURCE, 'lbm3d_trt_step'),
                                         _step_host(*key))
    return _STEP_KERNELS_3D[key]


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


