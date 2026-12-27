"""Fused finite-volume kernels of compressible_flow (core.kernels raw twins: one RawKernel per phase, the array
formulation as its host twin) on the uniform physical window of a 2D or 3D grid, float32:

1. primitives: the padded primitive state (rho, u_a, p; two ghost layers per side, corners included) of a conserved
   state. A ghost cell follows the axis-by-axis fill backwards (last axis first) to the window cell it mirrors, then
   applies the face rules it crossed in the order of the fill, so one launch writes every layer race free.
2. fluxes: one flux per face of every swept axis into a scratch array: MUSCL (minmod; first order next to solids and
   where a face state loses positivity), solid mirrors, HLLC, viscous stress and conduction.
3. update: the flux differences and the well-balanced gravity source of a cell in one SSP-RK2 stage.
4. limits: per thread block the largest and the summed sum_a |u_a| + c and the smallest density and pressure of the gas
   cells (combined on the host: one read).
5. publish: the SI fields of a conserved state.

A face flux is evaluated once and read by both its cells (and the two ends of a periodic axis evaluate the same
arithmetic on the same values), so mass, momentum and energy are conserved to the rounding of the cell sums whatever the
compiler contracts. The host twins take cupy arrays too (.cpu with host params / face_kind): the reference the kernels
are checked and timed against.

Arrays, C-contiguous: conserved state and stage (n_vars, *window), primitives (n_vars, *(window + 4)), fluxes (swept
axes, n_vars, *(window + 1)): face f of an axis lies between its window cells f - 1 and f, the other axes use their
cell index (their last row stays unwritten). swept / limiting: bit a = axis a."""
from typing import NamedTuple

import numpy as np

from ...core.backend import array_module_of, cp
from ...core.constants import DTYPE
from ...core.kernels import raw_twin, twin

FACE_KINDS = ('wall', 'slip', 'inflow', 'outflow', 'pressure', 'periodic', 'isothermal')   # face_kind codes: the index
_MIRROR_KINDS = ('wall', 'slip', 'isothermal')   # mirrored ghosts (hydrostatic along gravity)
_AXIS_NAMES = 'xyz'
KERNEL_THREADS = 256        # threads per block (the shared arrays of gas_limits have this size)
MAX_KERNEL_CELLS = 2 ** 31 - 2 * KERNEL_THREADS   # int32 cell indices of the padded window
LIMIT_BLOCKS = 512          # most blocks of gas_limits: 8 kB of partial results per host read
N_LIMITS = 4                # largest rate, summed rate, smallest density, smallest pressure of one block

# params: every float constant of the kernels, computed in float64 and rounded once (gas_parameters)
_N_FACE_VALUES = 5          # per face: density or 2 T_wall, u_x, u_y, u_z (2 U_wall on an isothermal wall), pressure
_PARAM = {
    'GAMMA': 0, 'GAMMA_M1': 1, 'GAS_CONSTANT': 2, 'INV_GAS_CONSTANT': 3, 'INV_DX': 4, 'TWO_INV_DX': 5,
    'VISCOSITY': 6, 'CONDUCTIVITY': 7,
    'FACE_LAPSE': 8,        # per axis: g dx / 2 (exponent of the local isothermal equilibrium at a face, x rho / p)
    'GHOST_LAPSE': 11,      # per axis and ghost layer: g (1 + 2 layer) dx, the ghost-source distance (hi side; -: lo)
    'FACE_VALUES': 17,      # per face (x_lo, x_hi, y_lo, ...) x _N_FACE_VALUES
}
_N_PARAMS = _PARAM['FACE_VALUES'] + 6 * _N_FACE_VALUES


def gas_parameters(gamma, gas_constant, viscosity, prandtl, dx, gravity, faces):
    """Host (params float32, face_kind int32 (6,)) of one gas [SI] on cells of width dx; gravity (g_x, g_y, g_z), faces
    {face name: (kind, values)} of CompressibleFlow (z faces absent in 2D)."""
    params = np.zeros(_N_PARAMS, dtype=np.float64)
    params[_PARAM['GAMMA']] = gamma
    params[_PARAM['GAMMA_M1']] = gamma - 1.0
    params[_PARAM['GAS_CONSTANT']] = gas_constant
    params[_PARAM['INV_GAS_CONSTANT']] = 1.0 / gas_constant
    params[_PARAM['INV_DX']] = 1.0 / dx
    params[_PARAM['TWO_INV_DX']] = 2.0 / dx
    params[_PARAM['VISCOSITY']] = viscosity
    params[_PARAM['CONDUCTIVITY']] = viscosity * gamma * gas_constant / ((gamma - 1.0) * prandtl)
    for axis in range(3):
        params[_PARAM['FACE_LAPSE'] + axis] = 0.5 * gravity[axis] * dx
        for layer in (0, 1):
            params[_PARAM['GHOST_LAPSE'] + 2 * axis + layer] = gravity[axis] * ((1 + 2 * layer) * dx)
    face_kind = np.zeros(6, dtype=np.int32)
    for face, (kind, values) in faces.items():
        index = 2 * _AXIS_NAMES.index(face[0]) + (1 if face.endswith('_hi') else 0)
        face_kind[index] = FACE_KINDS.index(kind)
        row = params[_PARAM['FACE_VALUES'] + _N_FACE_VALUES * index:][:_N_FACE_VALUES]
        if kind == 'inflow':
            row[:] = values                                  # density, u_x, u_y, u_z, pressure
        elif kind == 'pressure':
            row[4] = values[0]
        elif kind == 'isothermal':
            row[:4] = [2.0 * value for value in values]      # temperature, u_x, u_y, u_z
    return params.astype(DTYPE), face_kind


# HLLC flux (Toro; Davis wave speeds) along the face normal: inputs the left / right primitive states (density, normal
# velocity, two tangential velocities, pressure) and the ratio of specific heats; outputs the fluxes of mass, normal
# momentum, the two tangential momenta and total energy E = p / (gamma - 1) + rho |u|^2 / 2. A mirrored state pair
# (wall) gives S* = 0: zero mass and energy flux, the pressure as the normal momentum flux.
_HLLC_SOURCE = r'''
    const float g1 = gamma - 1.f;
    const float c_l = sqrtf(gamma * p_l / rho_l);
    const float c_r = sqrtf(gamma * p_r / rho_r);
    const float s_l = fminf(un_l - c_l, un_r - c_r);
    const float s_r = fmaxf(un_l + c_l, un_r + c_r);
    const float e_l = p_l / g1 + 0.5f * rho_l * (un_l * un_l + ut_l * ut_l + uw_l * uw_l);
    const float e_r = p_r / g1 + 0.5f * rho_r * (un_r * un_r + ut_r * ut_r + uw_r * uw_r);
    const float m_l = rho_l * (s_l - un_l);
    const float m_r = rho_r * (s_r - un_r);
    const float s_m = (p_r - p_l + un_l * m_l - un_r * m_r) / (m_l - m_r);
    const bool left = s_m >= 0.f;
    const float rho = left ? rho_l : rho_r, un = left ? un_l : un_r, ut = left ? ut_l : ut_r;
    const float uw = left ? uw_l : uw_r, p = left ? p_l : p_r, e = left ? e_l : e_r;
    const float m = left ? m_l : m_r, s = left ? s_l : s_r;
    float fr = rho * un, fn = rho * un * un + p, ft = rho * un * ut, fw = rho * un * uw, fe = un * (e + p);
    if (s_l < 0.f && s_r > 0.f) {
        // star state of the upwind side: U* = m / (s - s_m) (1, s_m, ut, uw, e / rho + (s_m - un)(s_m + p / m))
        const float factor = m / (s - s_m);
        fr += s * (factor - rho);
        fn += s * (factor * s_m - rho * un);
        ft += s * (factor * ut - rho * ut);
        fw += s * (factor * uw - rho * uw);
        fe += s * (factor * (e / rho + (s_m - un) * (s_m + p / m)) - e);
    }
    if (s_l >= 0.f) {
        fr = rho_l * un_l; fn = rho_l * un_l * un_l + p_l; ft = rho_l * un_l * ut_l; fw = rho_l * un_l * uw_l;
        fe = un_l * (e_l + p_l);
    } else if (s_r <= 0.f) {
        fr = rho_r * un_r; fn = rho_r * un_r * un_r + p_r; ft = rho_r * un_r * ut_r; fw = rho_r * un_r * uw_r;
        fe = un_r * (e_r + p_r);
    }
    f_rho = fr; f_mn = fn; f_mt = ft; f_mw = fw; f_e = fe;
'''
_hllc_gpu = cp.ElementwiseKernel(
    'float32 rho_l, float32 un_l, float32 ut_l, float32 uw_l, float32 p_l, float32 rho_r, float32 un_r, '
    'float32 ut_r, float32 uw_r, float32 p_r, float32 gamma',
    'float32 f_rho, float32 f_mn, float32 f_mt, float32 f_mw, float32 f_e',
    _HLLC_SOURCE, 'compressible_hllc_flux')


def _hllc_host(rho_l, un_l, ut_l, uw_l, p_l, rho_r, un_r, ut_r, uw_r, p_r, gamma):
    """numpy twin of the HLLC flux kernel (same arithmetic, float32)."""
    f32 = np.float32
    gamma = f32(gamma)
    g1 = gamma - f32(1.0)
    half = f32(0.5)
    c_l = np.sqrt(gamma * p_l / rho_l)
    c_r = np.sqrt(gamma * p_r / rho_r)
    s_l = np.minimum(un_l - c_l, un_r - c_r)
    s_r = np.maximum(un_l + c_l, un_r + c_r)
    e_l = p_l / g1 + half * rho_l * (un_l * un_l + ut_l * ut_l + uw_l * uw_l)
    e_r = p_r / g1 + half * rho_r * (un_r * un_r + ut_r * ut_r + uw_r * uw_r)
    m_l = rho_l * (s_l - un_l)
    m_r = rho_r * (s_r - un_r)
    s_m = (p_r - p_l + un_l * m_l - un_r * m_r) / (m_l - m_r)
    left = s_m >= f32(0.0)

    def pick(a, b):
        return np.where(left, a, b)
    rho, un, ut, uw, p, e = pick(rho_l, rho_r), pick(un_l, un_r), pick(ut_l, ut_r), pick(uw_l, uw_r), \
        pick(p_l, p_r), pick(e_l, e_r)
    m, s = pick(m_l, m_r), pick(s_l, s_r)
    fr, fn, ft, fw, fe = rho * un, rho * un * un + p, rho * un * ut, rho * un * uw, un * (e + p)
    star = (s_l < f32(0.0)) & (s_r > f32(0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        factor = m / (s - s_m)
        star_flux = (fr + s * (factor - rho), fn + s * (factor * s_m - rho * un), ft + s * (factor * ut - rho * ut),
                     fw + s * (factor * uw - rho * uw),
                     fe + s * (factor * (e / rho + (s_m - un) * (s_m + p / m)) - e))
    flux = [np.where(star, starred, plain) for starred, plain in zip(star_flux, (fr, fn, ft, fw, fe))]
    left_flux = (rho_l * un_l, rho_l * un_l * un_l + p_l, rho_l * un_l * ut_l, rho_l * un_l * uw_l,
                 un_l * (e_l + p_l))
    right_flux = (rho_r * un_r, rho_r * un_r * un_r + p_r, rho_r * un_r * ut_r, rho_r * un_r * uw_r,
                  un_r * (e_r + p_r))
    supersonic_left, supersonic_right = s_l >= f32(0.0), s_r <= f32(0.0)
    return tuple(np.where(supersonic_left, lf, np.where(supersonic_right, rf, value)).astype(np.float32)
                 for lf, rf, value in zip(left_flux, right_flux, flux))


hllc_flux = twin('fluid.compressible_hllc_flux', _hllc_gpu, _hllc_host)


# ---- device kernels ----
# macros: NDIM (2 / 3), GRAVITY, VISCOUS (0 / 1), KIND_* (FACE_KINDS codes) and PARAM_* (_PARAM offsets)
_SHARED_SOURCE = r'''
#define NV (NDIM + 2)
typedef long long index_t;   // component offsets: n_vars x cells may exceed int32

__device__ __forceinline__ bool is_mirror(const int kind)
{
    return kind == KIND_WALL || kind == KIND_SLIP || kind == KIND_ISOTHERMAL;
}

// primitive (rho, u_a, p) of one cell of a conserved state (rho, rho u_a, E)
__device__ __forceinline__ void load_primitive(const float* state, const index_t cell, const index_t n_cells,
                                               const float gamma_m1, float* q)
{
    const float rho = state[cell];
    q[0] = rho;
    float kinetic = 0.f;
#pragma unroll
    for (int d = 0; d < NDIM; ++d) {
        const float momentum = state[(1 + d) * n_cells + cell];
        q[1 + d] = momentum / rho;
        kinetic += momentum * q[1 + d];
    }
    q[NV - 1] = gamma_m1 * (state[(NV - 1) * n_cells + cell] - 0.5f * kinetic);
}
'''

_PRIMITIVES_SOURCE = r'''
// the rule of `face` for its ghost layer (0 next to the window) on the values copied from the source cell
__device__ __forceinline__ void apply_face(float* q, const int face, const int layer, const int kind,
                                           const float* params, const bool no_slip)
{
    const int axis = face >> 1;
    const float* values = params + PARAM_FACE_VALUES + 5 * face;
    if (is_mirror(kind)) {
#if GRAVITY
        const float lapse = params[PARAM_GHOST_LAPSE + 2 * axis + layer];
        if (lapse != 0.f) {   // hydrostatic ghost: along the source cell's local isothermal equilibrium
            const float factor = expf(q[0] * ((face & 1) ? lapse : -lapse) / q[NV - 1]);
            q[0] *= factor;
            q[NV - 1] *= factor;
        }
#endif
        const bool all_components = no_slip && kind != KIND_SLIP;
#pragma unroll
        for (int d = 0; d < NDIM; ++d)
            if (all_components || d == axis) q[1 + d] = -q[1 + d];
    }
    if (kind == KIND_ISOTHERMAL) {   // moving no-slip wall: the tangential ghost velocity 2 U - u
#pragma unroll
        for (int d = 0; d < NDIM; ++d)
            if (d != axis) q[1 + d] += values[1 + d];
    }
    if (kind == KIND_PRESSURE) q[NV - 1] = values[4];
}

extern "C" __global__
void gas_primitives(const float* __restrict__ state, const float* __restrict__ params,
                    const int* __restrict__ face_kind, const int wx, const int wy, const int wz,
                    float* __restrict__ padded)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    const int count[3] = {wx, wy, wz};
    int p[3] = {0, 0, 0};   // padded coordinates (the window starts at 2), moved to the source cell below
#if NDIM == 3
    const int row = wz + 4, plane = (wy + 4) * row;
    const index_t n_padded = (index_t)(wx + 4) * plane;
    p[2] = n % row; p[1] = (n / row) % (wy + 4); p[0] = n / plane;
#else
    const int row = wy + 4;
    const index_t n_padded = (index_t)(wx + 4) * row;
    p[1] = n % row; p[0] = n / row;
#endif
    if (n >= n_padded) return;

    // faces crossed on the way back to the window: 4 bits (2 face + layer) each, the last crossed on top; at most two
    // per axis (a one-cell axis reaches its second layer through the other side's first)
    int crossed = 0, n_crossed = 0;
    bool fixed_state = false;   // an inflow ghost: constant, whatever lies behind it
#pragma unroll
    for (int a = NDIM - 1; a >= 0; --a) {
        while (!fixed_state && (p[a] < 2 || p[a] >= count[a] + 2)) {
            const bool low = p[a] < 2;
            const int layer = low ? 1 - p[a] : p[a] - count[a] - 2;
            const int face = 2 * a + (low ? 0 : 1), kind = face_kind[face];
            crossed = (crossed << 4) | (2 * face + layer);
            ++n_crossed;
            if (kind == KIND_INFLOW) fixed_state = true;
            else if (kind == KIND_PERIODIC) p[a] = low ? count[a] + 1 - layer : 2 + layer;
            else if (is_mirror(kind)) p[a] = low ? 2 + layer : count[a] + 1 - layer;
            else p[a] = low ? 2 : count[a] + 1;
        }
    }
    float q[NV];
    if (fixed_state) {
        const float* values = params + PARAM_FACE_VALUES + 5 * ((crossed & 15) >> 1);
        q[0] = values[0];
#pragma unroll
        for (int d = 0; d < NDIM; ++d) q[1 + d] = values[1 + d];
        q[NV - 1] = values[4];
        crossed >>= 4;
        --n_crossed;
    } else {
#if NDIM == 3
        const index_t cell = ((index_t)(p[0] - 2) * wy + (p[1] - 2)) * wz + (p[2] - 2);
        const index_t n_cells = (index_t)wx * wy * wz;
#else
        const index_t cell = (index_t)(p[0] - 2) * wy + (p[1] - 2);
        const index_t n_cells = (index_t)wx * wy;
#endif
        load_primitive(state, cell, n_cells, params[PARAM_GAMMA_M1], q);
    }
    const bool no_slip = params[PARAM_VISCOSITY] != 0.f;
    for (; n_crossed > 0; --n_crossed, crossed >>= 4) {
        const int face = (crossed & 15) >> 1;
        apply_face(q, face, crossed & 1, face_kind[face], params, no_slip);
    }
#pragma unroll
    for (int v = 0; v < NV; ++v) padded[v * n_padded + n] = q[v];
}
'''

_FLUXES_SOURCE = r'''
__device__ __forceinline__ float minmod(const float a, const float b)
{
    return a * b > 0.f ? (fabsf(a) < fabsf(b) ? a : b) : 0.f;
}

__device__ __forceinline__ void hllc(const float rho_l, const float un_l, const float ut_l, const float uw_l,
                                     const float p_l, const float rho_r, const float un_r, const float ut_r,
                                     const float uw_r, const float p_r, const float gamma, float& f_rho, float& f_mn,
                                     float& f_mt, float& f_mw, float& f_e)
{
''' + _HLLC_SOURCE + r'''
}

extern "C" __global__
void gas_fluxes(const float* __restrict__ padded, const bool* __restrict__ gas_padded,
                const float* __restrict__ params, const int* __restrict__ face_kind, const int swept, const int wx,
                const int wy, const int wz, float* __restrict__ fluxes)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;   // cell of the (count + 1) box of face indices
    const int count[3] = {wx, wy, wz};
#if NDIM == 3
    const int row = wz + 1, plane = (wy + 1) * row;
    const index_t box = (index_t)(wx + 1) * plane;
    const int c[3] = {n / plane, (n / row) % (wy + 1), n % row};
    const int stride[3] = {(wy + 4) * (wz + 4), wz + 4, 1};
#else
    const int row = wy + 1;
    const index_t box = (index_t)(wx + 1) * row;
    const int c[3] = {n / row, n % row, 0};
    const int stride[3] = {wy + 4, 1, 0};
#endif
    if (n >= box) return;
    const index_t n_padded = (index_t)(wx + 4) * stride[0];
    int slot = -1;   // index of the axis among the swept ones
#pragma unroll
    for (int a = 0; a < NDIM; ++a) {
        if (!((swept >> a) & 1)) continue;
        ++slot;
        bool is_face = true;
        int cell_l = 0;   // padded index of the cell on the low side of face c[a]
#pragma unroll
        for (int b = 0; b < NDIM; ++b) {
            if (b != a && c[b] >= count[b]) is_face = false;
            cell_l += (c[b] + (b == a ? 1 : 2)) * stride[b];
        }
        if (!is_face) continue;
        const int s = stride[a], cell_r = cell_l + s;
        const bool gas_l = gas_padded[cell_l], gas_r = gas_padded[cell_r];
        if (!gas_l && !gas_r) continue;   // read by solid cells only: never used

        float q_l[NV], q_r[NV], base_l[NV], base_r[NV], left[NV], right[NV];
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            base_l[v] = q_l[v] = padded[v * n_padded + cell_l];
            base_r[v] = q_r[v] = padded[v * n_padded + cell_r];
        }
#if GRAVITY
        // well-balanced: density and pressure reconstructed as deviations from each cell's local isothermal
        // equilibrium, whose face values are the first-order states (grow = q0(x_k + dx / 2) / q_k)
        const float lapse = params[PARAM_FACE_LAPSE + a];
        float grow_l = 1.f, grow_r = 1.f;
        if (lapse != 0.f) {
            grow_l = expf(q_l[0] * lapse / q_l[NV - 1]);
            grow_r = expf(q_r[0] * lapse / q_r[NV - 1]);
            base_l[0] *= grow_l; base_l[NV - 1] *= grow_l;
            base_r[0] /= grow_r; base_r[NV - 1] /= grow_r;
        }
#endif
        if (gas_l && gas_r) {
            const bool smooth_l = gas_padded[cell_l - s], smooth_r = gas_padded[cell_r + s];
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                const float outer_l = padded[v * n_padded + cell_l - s], outer_r = padded[v * n_padded + cell_r + s];
                float minus_l = q_l[v] - outer_l, plus_l = q_r[v] - q_l[v];
                float minus_r = q_r[v] - q_l[v], plus_r = outer_r - q_r[v];
#if GRAVITY
                if (lapse != 0.f && (v == 0 || v == NV - 1)) {
                    minus_l = q_l[v] / (grow_l * grow_l) - outer_l;
                    plus_l = q_r[v] - q_l[v] * grow_l * grow_l;
                    minus_r = q_r[v] / (grow_r * grow_r) - q_l[v];
                    plus_r = outer_r - q_r[v] * grow_r * grow_r;
                }
#endif
                left[v] = base_l[v] + 0.5f * (smooth_l ? minmod(minus_l, plus_l) : 0.f);
                right[v] = base_r[v] - 0.5f * (smooth_r ? minmod(minus_r, plus_r) : 0.f);
            }
            if (!(left[0] > 0.f && left[NV - 1] > 0.f && right[0] > 0.f && right[NV - 1] > 0.f)) {
#pragma unroll
                for (int v = 0; v < NV; ++v) { left[v] = base_l[v]; right[v] = base_r[v]; }
            }
        } else {   // one solid side: the gas cell's first-order state against its mirror
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                const float value = gas_l ? base_l[v] : base_r[v];
                left[v] = v == 1 + a && !gas_l ? -value : value;
                right[v] = v == 1 + a && gas_l ? -value : value;
            }
        }

        float flux[NV], flux_w;
        const int t = a == 0 ? 2 : 1;   // components of the tangential velocities, ascending axes
#if NDIM == 3
        const int w = a == 2 ? 2 : 3;
        const float uw_l = left[w], uw_r = right[w];
#else
        const float uw_l = 0.f, uw_r = 0.f;
#endif
        hllc(left[0], left[1 + a], left[t], uw_l, left[NV - 1], right[0], right[1 + a], right[t], uw_r, right[NV - 1],
             params[PARAM_GAMMA], flux[0], flux[1 + a], flux[t], flux_w, flux[NV - 1]);
#if NDIM == 3
        flux[w] = flux_w;
#endif

#if VISCOUS
        // F -= (0, tau_a., u . tau_a + k dT/dx_a): normal derivatives by the two cells (a solid side: its no-slip
        // adiabatic mirror), tangential ones the mean of their central differences (0 at a face with a solid side)
        const float mu = params[PARAM_VISCOSITY], inv_dx = params[PARAM_INV_DX];
        const float inv_r = params[PARAM_INV_GAS_CONSTANT];
        float temperature_l = q_l[NV - 1] / q_l[0] * inv_r, temperature_r = q_r[NV - 1] / q_r[0] * inv_r;
        if (!gas_l) temperature_l = temperature_r;
        if (!gas_r) temperature_r = temperature_l;
        // isothermal outer wall: the ghost temperature 2 T_wall - T of the gas cell, in the conduction only
        if (c[a] == 0 && face_kind[2 * a] == KIND_ISOTHERMAL)
            temperature_l = params[PARAM_FACE_VALUES + 5 * (2 * a)] - temperature_r;
        if (c[a] == count[a] && face_kind[2 * a + 1] == KIND_ISOTHERMAL)
            temperature_r = params[PARAM_FACE_VALUES + 5 * (2 * a + 1)] - temperature_l;
        float velocity_l[NDIM], velocity_r[NDIM], gradient[NDIM][NDIM];   // gradient[i][j] = d u_j / d x_i
#pragma unroll
        for (int d = 0; d < NDIM; ++d) {
            velocity_l[d] = gas_l ? q_l[1 + d] : -q_r[1 + d];
            velocity_r[d] = gas_r ? q_r[1 + d] : -q_l[1 + d];
            gradient[a][d] = (velocity_r[d] - velocity_l[d]) * inv_dx;
        }
        const float half_inv_dx = 0.5f * inv_dx;
#pragma unroll
        for (int b = 0; b < NDIM; ++b) {
            if (b == a) continue;
            const int across = stride[b];
#pragma unroll
            for (int d = 0; d < NDIM; ++d) {
                float mean = 0.f;
                if (gas_l && gas_r) {
                    const float* u = padded + (1 + d) * n_padded;
                    const float central_l = (u[cell_l + across] - u[cell_l - across]) * half_inv_dx;
                    const float central_r = (u[cell_r + across] - u[cell_r - across]) * half_inv_dx;
                    mean = 0.5f * (central_l + central_r);
                }
                gradient[b][d] = mean;
            }
        }
        float divergence = gradient[0][0];
#pragma unroll
        for (int d = 1; d < NDIM; ++d) divergence += gradient[d][d];
        float energy = params[PARAM_CONDUCTIVITY] * (temperature_r - temperature_l) * inv_dx;
#pragma unroll
        for (int d = 0; d < NDIM; ++d) {
            float stress = mu * (gradient[a][d] + gradient[d][a]);
            if (d == a) stress -= 2.f / 3.f * mu * divergence;
            flux[1 + d] -= stress;
            energy += 0.5f * (velocity_l[d] + velocity_r[d]) * stress;
        }
        flux[NV - 1] -= energy;
#endif
        const index_t first = (index_t)slot * NV * box + n;
#pragma unroll
        for (int v = 0; v < NV; ++v) fluxes[first + v * box] = flux[v];
    }
}
'''

_UPDATE_SOURCE = r'''
extern "C" __global__
void gas_update(const float* __restrict__ fluxes, const float* __restrict__ padded, const bool* __restrict__ gas,
                const float* __restrict__ params, const float h, const int second, const int swept, const int wx,
                const int wy, const int wz, float* __restrict__ state, float* __restrict__ stage)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
#if NDIM == 3
    const index_t n_cells = (index_t)wx * wy * wz;
    const int c[3] = {n / (wy * wz), (n / wz) % wy, n % wz};
    const int face_stride[3] = {(wy + 1) * (wz + 1), wz + 1, 1};
#else
    const index_t n_cells = (index_t)wx * wy;
    const int c[3] = {n / wy, n % wy, 0};
    const int face_stride[3] = {wy + 1, 1, 0};
#endif
    if (n >= n_cells) return;
    if (!gas[n]) {   // solid cells keep their quiet state
        if (!second) {
#pragma unroll
            for (int v = 0; v < NV; ++v) stage[v * n_cells + n] = state[v * n_cells + n];
        }
        return;
    }
    const index_t box = (index_t)(wx + 1) * face_stride[0];
    const int face = c[0] * face_stride[0] + c[1] * face_stride[1] + c[2] * face_stride[2];   // low face of the cell
    const float inv_dx = params[PARAM_INV_DX];
    float rate[NV];
#pragma unroll
    for (int v = 0; v < NV; ++v) rate[v] = 0.f;
    int slot = -1;
#pragma unroll
    for (int a = 0; a < NDIM; ++a) {
        if (!((swept >> a) & 1)) continue;
        ++slot;
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const float* flux = fluxes + ((index_t)slot * NV + v) * box + face;
            rate[v] -= (flux[face_stride[a]] - flux[0]) * inv_dx;
        }
    }
#if GRAVITY
    // S_a = 2 p sinh(b_a) / dx, b_a = g_a dx rho / (2 p): the flux difference of the cell's local isothermal
    // equilibrium (-> rho g_a), and its work
#if NDIM == 3
    const int stride[3] = {(wy + 4) * (wz + 4), wz + 4, 1};
    const int cell = (c[0] + 2) * stride[0] + (c[1] + 2) * stride[1] + (c[2] + 2);
#else
    const int stride[3] = {wy + 4, 1, 0};
    const int cell = (c[0] + 2) * stride[0] + (c[1] + 2);
#endif
    const index_t n_padded = (index_t)(wx + 4) * stride[0];
    const float rho = padded[cell], pressure = padded[(NV - 1) * n_padded + cell];
    float work = 0.f;
#pragma unroll
    for (int a = 0; a < NDIM; ++a) {
        const float lapse = params[PARAM_FACE_LAPSE + a];
        if (lapse == 0.f) continue;
        const float source = params[PARAM_TWO_INV_DX] * pressure * sinhf(lapse * rho / pressure);
        rate[1 + a] += source;
        work += padded[(1 + a) * n_padded + cell] * source;
    }
    rate[NV - 1] += work;
#endif
    // Heun: U1 = U + h L(U); U = (U + U1 + h L(U1)) / 2
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        const index_t index = v * n_cells + n;
        if (second) state[index] = 0.5f * (state[index] + (stage[index] + h * rate[v]));
        else stage[index] = state[index] + h * rate[v];
    }
}
'''

_LIMITS_SOURCE = r'''
extern "C" __global__
void gas_limits(const float* __restrict__ state, const bool* __restrict__ gas, const float* __restrict__ params,
                const int limiting, const int n_cells, float* __restrict__ partials)
{
    __shared__ float shared[4][256];
    const float gamma = params[PARAM_GAMMA], gamma_m1 = params[PARAM_GAMMA_M1];
    const float n_axes = (float)__popc((unsigned int)limiting);
    float largest = 0.f, total = 0.f;
    float lowest_density = __uint_as_float(0x7f800000u), lowest_pressure = lowest_density;   // +inf
    for (index_t cell = (index_t)blockIdx.x * blockDim.x + threadIdx.x; cell < n_cells;
         cell += (index_t)blockDim.x * gridDim.x) {
        if (!gas[cell]) continue;
        float q[NV];
        load_primitive(state, cell, n_cells, gamma_m1, q);
        // a NaN fails the comparison and stays one through the rate and the sum (fmaxf / fminf would drop it)
        const float squared = gamma * q[NV - 1] / q[0];
        float rate = n_axes * sqrtf(squared < 0.f ? 0.f : squared);
#pragma unroll
        for (int a = 0; a < NDIM; ++a)
            if ((limiting >> a) & 1) rate += fabsf(q[1 + a]);
        largest = fmaxf(largest, rate);
        total += rate;
        lowest_density = fminf(lowest_density, q[0]);
        lowest_pressure = fminf(lowest_pressure, q[NV - 1]);
    }
    const int lane = threadIdx.x;
    shared[0][lane] = largest; shared[1][lane] = total;
    shared[2][lane] = lowest_density; shared[3][lane] = lowest_pressure;
    __syncthreads();
    for (int reach = 128; reach > 0; reach >>= 1) {
        if (lane < reach) {
            shared[0][lane] = fmaxf(shared[0][lane], shared[0][lane + reach]);
            shared[1][lane] += shared[1][lane + reach];
            shared[2][lane] = fminf(shared[2][lane], shared[2][lane + reach]);
            shared[3][lane] = fminf(shared[3][lane], shared[3][lane + reach]);
        }
        __syncthreads();
    }
    if (lane < 4) partials[4 * blockIdx.x + lane] = shared[lane][0];
}
'''

_PUBLISH_SOURCE = r'''
extern "C" __global__
void gas_publish(const float* __restrict__ state, const bool* __restrict__ gas, const float* __restrict__ params,
                 const int wx, const int wy, const int wz, const int ox, const int oy, const int oz, const int ny,
                 const int nz, float* __restrict__ density, float* __restrict__ u_x, float* __restrict__ u_y,
                 float* __restrict__ u_z, float* __restrict__ u_abs, float* __restrict__ pressure,
                 float* __restrict__ temperature, float* __restrict__ mach)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
#if NDIM == 3
    const index_t n_cells = (index_t)wx * wy * wz;
    const int i = n / (wy * wz), j = (n / wz) % wy, k = n % wz;
#else
    const index_t n_cells = (index_t)wx * wy;
    const int i = n / wy, j = n % wy, k = 0;
#endif
    if (n >= n_cells) return;
    const index_t target = ((index_t)(i + ox) * ny + (j + oy)) * nz + (k + oz);
    if (!gas[n]) {
        density[target] = 0.f; u_x[target] = 0.f; u_y[target] = 0.f; u_abs[target] = 0.f;
        pressure[target] = 0.f; temperature[target] = 0.f; mach[target] = 0.f;
#if NDIM == 3
        u_z[target] = 0.f;
#endif
        return;
    }
    float q[NV];
    load_primitive(state, n, n_cells, params[PARAM_GAMMA_M1], q);
    float speed_squared = 0.f;
#pragma unroll
    for (int d = 0; d < NDIM; ++d) speed_squared += q[1 + d] * q[1 + d];
    const float speed = sqrtf(speed_squared);
    const float sound = sqrtf(fmaxf(params[PARAM_GAMMA] * q[NV - 1] / q[0], 0.f));
    density[target] = q[0];
    u_x[target] = q[1];
    u_y[target] = q[2];
#if NDIM == 3
    u_z[target] = q[3];
#endif
    u_abs[target] = speed;
    pressure[target] = q[NV - 1];
    temperature[target] = q[NV - 1] / (q[0] * params[PARAM_GAS_CONSTANT]);
    mach[target] = sound > 0.f ? speed / sound : 0.f;
}
'''


# ---- host twins: the array formulation (numpy; cupy arrays with host params as the reference) ----
def _minmod(a, b, xp):
    """minmod(a, b): the smaller magnitude where a and b share a sign, else 0."""
    return xp.where(a * b > 0.0, xp.where(xp.abs(a) < xp.abs(b), a, b), DTYPE(0.0))


def _layer(axis, index, component=None):
    """Index of padded layer `index` along axis (all components, or one), full extent on the other axes."""
    head = (slice(None),) if component is None else (component,)
    return head + (slice(None),) * axis + (index,)


def _swept_slots(swept, ndim) -> list:
    """[(flux slot, axis)] of the swept axes."""
    return list(enumerate(axis for axis in range(ndim) if (int(swept) >> axis) & 1))


def _face_fluxes(fluxes, slot, axis, counts):
    """View (n_vars, count + 1 faces, other axes' cells) of the fluxes through the faces normal to axis."""
    xp = array_module_of(fluxes)
    cells = tuple(slice(0, count) for other, count in enumerate(counts) if other != axis)
    return xp.moveaxis(fluxes[slot], axis + 1, 1)[(slice(None), slice(None)) + cells]


def _primitive(state, params, out):
    """Primitive (rho, u_a, p) of a conserved state into out (same shape)."""
    rho = state[0]
    out[0] = rho
    kinetic = None
    for axis in range(state.ndim - 1):
        out[1 + axis] = state[1 + axis] / rho
        term = state[1 + axis] * out[1 + axis]
        kinetic = term if kinetic is None else kinetic + term
    out[-1] = params[_PARAM['GAMMA_M1']] * (state[-1] - DTYPE(0.5) * kinetic)
    return out


def _fill_ghosts(padded, params, face_kind):
    """Two ghost layers per side (nearest layer on both sides first: a one-cell axis mirrors through the other side's
    ghost), axis by axis over the full extent of the other axes (later axes fill the corners)."""
    xp = array_module_of(padded)
    ndim = padded.ndim - 1
    last = ndim + 1
    for axis in range(ndim):
        count = padded.shape[axis + 1] - 4
        for layer in (0, 1):
            for side in (0, 1):
                face = 2 * axis + side
                kind = FACE_KINDS[int(face_kind[face])]
                values = params[_PARAM['FACE_VALUES'] + _N_FACE_VALUES * face:][:_N_FACE_VALUES]
                ghost = (1 - layer) if side == 0 else count + 2 + layer
                if kind == 'periodic':
                    source = (count + 1 - layer) if side == 0 else 2 + layer
                elif kind in _MIRROR_KINDS:
                    source = (2 + layer) if side == 0 else count + 1 - layer
                else:
                    source = 2 if side == 0 else count + 1
                if kind == 'inflow':
                    for component in range(ndim + 1):
                        padded[_layer(axis, ghost, component)] = values[component]
                    padded[_layer(axis, ghost, last)] = values[4]
                    continue
                padded[_layer(axis, ghost)] = padded[_layer(axis, source)]
                lapse = params[_PARAM['GHOST_LAPSE'] + 2 * axis + layer]
                if kind in _MIRROR_KINDS and lapse != 0.0:
                    # hydrostatic ghost: the mirrored density and pressure carried along the source cell's local
                    # isothermal equilibrium over the ghost-source distance (-(1 + 2 layer) dx on lo, + on hi)
                    factor = xp.exp(padded[_layer(axis, ghost, 0)] * (lapse if side else -lapse)
                                    / padded[_layer(axis, ghost, last)])
                    padded[_layer(axis, ghost, 0)] *= factor
                    padded[_layer(axis, ghost, last)] *= factor
                if kind in ('wall', 'isothermal'):
                    flipped = range(ndim) if params[_PARAM['VISCOSITY']] != 0.0 else (axis,)
                elif kind == 'slip':
                    flipped = (axis,)
                else:
                    flipped = ()
                for component in flipped:
                    padded[_layer(axis, ghost, 1 + component)] *= DTYPE(-1.0)
                if kind == 'isothermal':
                    # a moving no-slip wall: the ghost's tangential velocity 2 U_wall - u
                    for component in range(ndim):
                        if component != axis and values[1 + component] != 0.0:
                            padded[_layer(axis, ghost, 1 + component)] += values[1 + component]
                if kind == 'pressure':
                    padded[_layer(axis, ghost, last)] = values[4]


def _primitives_host(state, params, face_kind, wx, wy, wz, padded):
    interior = (slice(None),) + (slice(2, -2),) * (state.ndim - 1)
    _primitive(state, params, padded[interior])
    _fill_ghosts(padded, params, face_kind)


def _fluxes_host(padded, gas_padded, params, face_kind, swept, wx, wy, wz, fluxes):
    counts = tuple(size - 4 for size in padded.shape[1:])
    for slot, axis in _swept_slots(swept, padded.ndim - 1):
        target = _face_fluxes(fluxes, slot, axis, counts)
        for component, face_flux in enumerate(_axis_fluxes(padded, gas_padded, params, face_kind, axis)):
            target[component] = face_flux


def _axis_fluxes(padded, gas_padded, params, face_kind, axis) -> list:
    """Flux of every conserved component through the faces normal to axis, (count + 1, other axes' cells) each."""
    xp = array_module_of(padded)
    ndim = padded.ndim - 1
    last = ndim + 1
    count = padded.shape[axis + 1] - 4
    others = [other for other in range(ndim) if other != axis]
    # moved views: the axis next to the components; transverse interior (cells) or full padded (gradients)
    full = xp.moveaxis(padded, axis + 1, 1)
    gas_full = xp.moveaxis(gas_padded, axis, 0)
    transverse = (slice(2, -2),) * len(others)
    cells = full[(slice(None), slice(None)) + transverse]          # (n_vars, count + 4, interior...)
    gas = gas_full[(slice(None),) + transverse]                     # (count + 4, interior...)
    minus = cells[:, 1:-1] - cells[:, :-2]                         # padded cells 1 .. count + 2
    plus = cells[:, 2:] - cells[:, 1:-1]
    slope = _minmod(minus, plus, xp)
    del minus, plus
    centre_l, centre_r = cells[:, 1:count + 2], cells[:, 2:count + 3]   # faces between padded k, k + 1
    lapse = params[_PARAM['FACE_LAPSE'] + axis]
    if lapse != 0.0:
        # well-balanced: density and pressure reconstructed as deviations from each cell's local isothermal
        # equilibrium q0(x) = q exp(g (x - x_k) / (R T_k)) (b = g dx / (2 R T) = g dx rho / (2 p)), whose face
        # values are the first-order states: a discrete isothermal atmosphere has equal face states
        grow = xp.exp(cells[0] * lapse / cells[-1])   # q0(x_k + dx/2) / q_k
        inner_grow = grow[1:-1]
        for component in (0, last):
            values = cells[component]
            centre = values[1:-1]
            slope[component] = _minmod(centre / (inner_grow * inner_grow) - values[:-2],
                                       values[2:] - centre * inner_grow * inner_grow, xp)
        base_l, base_r = centre_l.copy(), centre_r.copy()
        for component in (0, last):
            base_l[component] *= grow[1:count + 2]
            base_r[component] /= grow[2:count + 3]
        del grow, inner_grow
    else:
        base_l, base_r = centre_l, centre_r
    slope *= (gas[1:-1] & gas[:-2] & gas[2:])                      # first order next to solids
    half = DTYPE(0.5)
    left = base_l + half * slope[:, 0:count + 1]
    right = base_r - half * slope[:, 1:count + 2]
    del slope
    normal = 1 + axis
    positive = ((left[0] > 0.0) & (left[-1] > 0.0) & (right[0] > 0.0) & (right[-1] > 0.0))
    left = xp.where(positive, left, base_l)
    right = xp.where(positive, right, base_r)
    solid_l, solid_r = ~gas[1:count + 2], ~gas[2:count + 3]
    # a face with one solid side: the gas cell's (first-order, with gravity hydrostatic) face state against its mirror
    # (zero normal velocity at the face)
    mirror_r = base_l.copy()
    mirror_r[normal] *= DTYPE(-1.0)
    mirror_l = base_r.copy()
    mirror_l[normal] *= DTYPE(-1.0)
    left = xp.where(solid_r & ~solid_l, base_l, xp.where(solid_l & ~solid_r, mirror_l, left))
    right = xp.where(solid_r & ~solid_l, mirror_r, xp.where(solid_l & ~solid_r, base_r, right))
    del base_l, base_r
    del mirror_l, mirror_r
    tangential = [1 + other for other in others]
    zero = DTYPE(0.0)
    flux = hllc_flux(left[0], left[normal], left[tangential[0]], left[tangential[1]] if len(others) > 1 else zero,
                     left[-1], right[0], right[normal], right[tangential[0]],
                     right[tangential[1]] if len(others) > 1 else zero, right[-1], params[_PARAM['GAMMA']])
    components = [None] * (ndim + 2)
    components[0], components[normal], components[-1] = flux[0], flux[1], flux[4]
    for index, component in enumerate(tangential):
        components[component] = flux[2 + index]
    if params[_PARAM['VISCOSITY']] != 0.0:
        _subtract_viscous(full, gas_full, params, face_kind, axis, others, count, components)
    return components


def _subtract_viscous(full, gas_full, params, face_kind, axis, others, count, components):
    """Navier-Stokes stress and conduction through the faces normal to axis: F -= (0, tau_a., u . tau_a + k dT/dx_a);
    normal derivatives by the two cells (a solid side: its no-slip adiabatic mirror), tangential ones by the mean
    of the two cells' central differences (0 at a face with a solid side)."""
    xp = array_module_of(full)
    mu, conductivity = params[_PARAM['VISCOSITY']], params[_PARAM['CONDUCTIVITY']]
    inverse_r, inv_dx = params[_PARAM['INV_GAS_CONSTANT']], params[_PARAM['INV_DX']]
    half = DTYPE(0.5)
    transverse = (slice(2, -2),) * len(others)
    ndim = full.ndim - 1
    cells = full[(slice(None), slice(None)) + transverse]
    gas = gas_full[(slice(None),) + transverse]
    solid_l, solid_r = ~gas[1:count + 2], ~gas[2:count + 3]
    wall_face = solid_l | solid_r
    velocity_l = [cells[1 + c, 1:count + 2] for c in range(ndim)]
    velocity_r = [cells[1 + c, 2:count + 3] for c in range(ndim)]
    temperature_l = cells[-1, 1:count + 2] / cells[0, 1:count + 2] * inverse_r
    temperature_r = cells[-1, 2:count + 3] / cells[0, 2:count + 3] * inverse_r
    # no-slip adiabatic mirror of the gas side for a solid neighbour
    velocity_l = [xp.where(solid_l, -right, left) for left, right in zip(velocity_l, velocity_r)]
    velocity_r = [xp.where(solid_r, -left, right) for left, right in zip(velocity_l, velocity_r)]
    temperature_l = xp.where(solid_l, temperature_r, temperature_l)
    temperature_r = xp.where(solid_r, temperature_l, temperature_r)
    # isothermal outer walls: the ghost temperature 2 T_wall - T of the gas cell (conduction to the wall over
    # dx / 2; the ghost state itself is the adiabatic mirror of the Riemann flux)
    isothermal = FACE_KINDS.index('isothermal')
    lo, hi = 2 * axis, 2 * axis + 1
    if int(face_kind[lo]) == isothermal:
        temperature_l[0] = params[_PARAM['FACE_VALUES'] + _N_FACE_VALUES * lo] - temperature_r[0]
    if int(face_kind[hi]) == isothermal:
        temperature_r[count] = params[_PARAM['FACE_VALUES'] + _N_FACE_VALUES * hi] - temperature_l[count]
    gradient = [[None] * ndim for _ in range(ndim)]   # gradient[i][j] = d u_j / d x_i at the faces
    for c in range(ndim):
        gradient[axis][c] = (velocity_r[c] - velocity_l[c]) * inv_dx
    for position, other in enumerate(others):
        moved_axis = 2 + position   # the other axis in the moved (component, axis, others...) array
        upper_index = [slice(None), slice(None)] + [slice(2, -2)] * len(others)
        lower_index = list(upper_index)
        size = full.shape[moved_axis]
        upper_index[moved_axis] = slice(3, size - 1)    # the transverse interior shifted by +1 / -1 cell
        lower_index[moved_axis] = slice(1, size - 3)
        upper, lower = full[tuple(upper_index)], full[tuple(lower_index)]
        for c in range(ndim):
            central = (upper[1 + c] - lower[1 + c]) * (half * inv_dx)   # every padded cell along axis
            face = half * (central[1:count + 2] + central[2:count + 3])
            gradient[other][c] = xp.where(wall_face, DTYPE(0.0), face)
    divergence = gradient[0][0]
    for c in range(1, ndim):
        divergence = divergence + gradient[c][c]
    two_thirds = DTYPE(2.0 / 3.0)
    energy = conductivity * (temperature_r - temperature_l) * inv_dx
    for c in range(ndim):
        stress = mu * (gradient[axis][c] + gradient[c][axis])
        if c == axis:
            stress = stress - two_thirds * mu * divergence
        components[1 + c] = components[1 + c] - stress
        energy = energy + half * (velocity_l[c] + velocity_r[c]) * stress
    components[-1] = components[-1] - energy


def _add_gravity(primitive, params, rate):
    """Well-balanced gravity source of the primitive window state: momentum S_a = (p0(x + dx/2) - p0(x - dx/2)) / dx =
    2 p sinh(b_a) / dx along each gravity axis (p0 the cell's local isothermal equilibrium, b_a = g_a dx rho / (2 p) =
    g_a dx / (2 R T); -> rho g_a), energy u . S (the work of the same force)."""
    xp = array_module_of(primitive)
    rho, pressure = primitive[0], primitive[-1]
    work = None
    for axis in range(primitive.ndim - 1):
        lapse = params[_PARAM['FACE_LAPSE'] + axis]
        if lapse == 0.0:
            continue
        source = params[_PARAM['TWO_INV_DX']] * pressure * xp.sinh(lapse * rho / pressure)
        rate[1 + axis] += source
        term = primitive[1 + axis] * source
        work = term if work is None else work + term
    if work is not None:
        rate[-1] += work


def _update_host(fluxes, padded, gas, params, h, second, swept, wx, wy, wz, state, stage):
    """stage = state + h L (first), state = (state + stage + h L) / 2 (second); L is 0 on solid cells."""
    xp = array_module_of(state)
    ndim = state.ndim - 1
    if int(second):
        rate = xp.zeros_like(state)
    else:   # the stage takes the rate, then the state
        rate = stage
        rate.fill(0.0)
    scale = params[_PARAM['INV_DX']]
    for slot, axis in _swept_slots(swept, ndim):
        faces = _face_fluxes(fluxes, slot, axis, state.shape[1:])
        moved_rate = xp.moveaxis(rate, axis + 1, 1)
        for component in range(ndim + 2):
            moved_rate[component] -= (faces[component, 1:] - faces[component, :-1]) * scale
    _add_gravity(padded[(slice(None),) + (slice(2, -2),) * ndim], params, rate)
    rate *= gas
    rate *= h
    if int(second):
        rate += stage
        state += rate
        state *= DTYPE(0.5)
    else:
        rate += state


def _sound_speed(rho, pressure, params):
    xp = array_module_of(rho)
    return xp.sqrt(xp.maximum(params[_PARAM['GAMMA']] * pressure / rho, DTYPE(0.0)))


def _limits_host(state, gas, params, limiting, n_cells, partials):
    """The whole window in the first row, the neutral values in the rest."""
    xp = array_module_of(state)
    primitive = _primitive(state, params, xp.empty_like(state))
    rho, pressure = primitive[0], primitive[-1]
    axes = [axis for axis in range(state.ndim - 1) if (int(limiting) >> axis) & 1]
    rate = DTYPE(len(axes)) * _sound_speed(rho, pressure, params)
    for axis in axes:
        rate = rate + xp.abs(primitive[1 + axis])
    zero, big = DTYPE(0.0), DTYPE(np.inf)
    gas_rate = xp.where(gas, rate, zero)
    partials[:, :2] = zero
    partials[:, 2:] = big
    partials[0] = xp.stack([gas_rate.max(), gas_rate.sum(), xp.where(gas, rho, big).min(),
                            xp.where(gas, pressure, big).min()])


def _publish_host(state, gas, params, wx, wy, wz, ox, oy, oz, ny, nz, density, u_x, u_y, u_z, u_abs, pressure,
                  temperature, mach):
    xp = array_module_of(state)
    ndim = state.ndim - 1
    window = tuple(slice(int(start), int(start) + count) for start, count in zip((ox, oy, oz), state.shape[1:]))
    primitive = _primitive(state, params, xp.empty_like(state))
    zero = DTYPE(0.0)
    rho, p = primitive[0], primitive[-1]
    speed_squared = xp.zeros(state.shape[1:], dtype=DTYPE)
    for axis, target in enumerate((u_x, u_y, u_z)[:ndim]):
        target[window] = xp.where(gas, primitive[1 + axis], zero)
        speed_squared += primitive[1 + axis] * primitive[1 + axis]
    speed = xp.sqrt(speed_squared)
    sound = _sound_speed(rho, p, params)
    density[window] = xp.where(gas, rho, zero)
    pressure[window] = xp.where(gas, p, zero)
    temperature[window] = xp.where(gas, p / (rho * params[_PARAM['GAS_CONSTANT']]), zero)
    u_abs[window] = xp.where(gas, speed, zero)
    mach[window] = xp.where(gas & (sound > 0.0), speed / xp.where(sound > 0.0, sound, DTYPE(1.0)), zero)


# ---- variants ----
class GasKernels(NamedTuple):
    """The raw twins kernel(grid, block, args) of one variant (gas_kernels)."""
    primitives: object   # (state, params, face_kind, wx, wy, wz, padded), over the padded cells
    fluxes: object       # (padded, gas_padded, params, face_kind, swept, wx, wy, wz, fluxes), over the face box
    update: object       # (fluxes, padded, gas, params, h, second, swept, wx, wy, wz, state, stage), over the cells
    limits: object       # (state, gas, params, limiting, n_cells, partials (blocks, N_LIMITS)), KERNEL_THREADS each
    publish: object      # (state, gas, params, wx, wy, wz, ox, oy, oz, ny, nz, density, u_x, u_y, u_z, u_abs,
    #                      pressure, temperature, mach), over the cells; the fields are full-grid (.., ny[, nz])


_DEFINES = ''.join([f'#define KIND_{kind.upper()} {code}\n' for code, kind in enumerate(FACE_KINDS)]
                   + [f'#define PARAM_{name} {offset}\n' for name, offset in _PARAM.items()])
_VARIANTS = {}   # (entry, macros) -> raw twin


def _variant(entry, source, host, **macros):
    """raw twin of `entry` compiled with the macros it tests, built at the first request."""
    key = (entry, tuple(macros.items()))
    if key not in _VARIANTS:
        defines = _DEFINES + ''.join(f'#define {name} {int(value)}\n' for name, value in macros.items())
        suffix = ''.join(f'_{name.lower()}{int(value)}' for name, value in macros.items())
        _VARIANTS[key] = raw_twin(f'fluid.{entry}{suffix}', cp.RawKernel(defines + _SHARED_SOURCE + source, entry),
                                  host)
    return _VARIANTS[key]


def gas_kernels(ndim, viscous, gravity) -> GasKernels:
    """Kernels of a 2D / 3D window, with the viscous fluxes and the well-balanced gravity compiled in or out (the host
    twins read both from params)."""
    if ndim not in (2, 3):
        raise ValueError(f'gas_kernels: ndim must be 2 or 3, got {ndim}')
    viscous, gravity = bool(viscous), bool(gravity)
    return GasKernels(
        primitives=_variant('gas_primitives', _PRIMITIVES_SOURCE, _primitives_host, NDIM=ndim, GRAVITY=gravity),
        fluxes=_variant('gas_fluxes', _FLUXES_SOURCE, _fluxes_host, NDIM=ndim, GRAVITY=gravity, VISCOUS=viscous),
        update=_variant('gas_update', _UPDATE_SOURCE, _update_host, NDIM=ndim, GRAVITY=gravity),
        limits=_variant('gas_limits', _LIMITS_SOURCE, _limits_host, NDIM=ndim),
        publish=_variant('gas_publish', _PUBLISH_SOURCE, _publish_host, NDIM=ndim))


def kernel_grid(n_threads) -> tuple:
    """(grid, block) of a one-thread-per-index launch over n_threads indices."""
    return (-(-int(n_threads) // KERNEL_THREADS),), (KERNEL_THREADS,)


def limit_blocks(n_cells) -> int:
    """Blocks of a gas_limits launch over n_cells window cells (= rows of its partials)."""
    return min(LIMIT_BLOCKS, -(-int(n_cells) // KERNEL_THREADS))
