"""Fused kernels of the 2D E_z-polarisation Yee engine, each a core.kernels twin (cupy kernel + numpy twin of the same
call; numba twins for the two Yee updates): the numpy twins below every cupy source must follow any change to it.
Stepper precisions (explicit_kernels single / double): RawKernels are RealRawKernels (real_t compiled per field
dtype), ElementwiseKernels take the field dtype as T (materials stay float32, q_accum float32); scalars are passed in
the engine's real type."""
import numpy as np

from ....core.backend import cp
from ....core.kernels import real_raw_twin, twin


_BLOCK = (32, 8, 1)


# Uniform coefficient storage (both engines, fdtd_2d_base "Coefficient storage"): da / db (and ca when sigma_e is 0
# everywhere) may be ONE value, a (1,) array, instead of an (nx, ny) one; the Yee / conformal kernels take an int flag
# per such pair (h_uniform, ca_uniform) and read entry 0 for every cell. Twins: the numpy ones broadcast the value over
# the grid (host_coefficient), the numba ones get it as (1, 1) and read [0, 0] (every array a numba twin indexes is 2D).
def host_coefficient(values, uniform, shape):
    """numpy twins: the full-grid (read-only when broadcast) view of a coefficient storage."""
    return np.broadcast_to(values.reshape(1, 1), shape) if uniform else values


def numba_coefficient(values, uniform):
    """numba twins: a coefficient storage as a 2D array ((1, 1) when uniform, read at [0, 0])."""
    return values.reshape(1, 1) if uniform else values


# Periodic axes (periodic_x / periodic_y = 1) wrap the Yee stencil: the last H row/column differences
# Ez against cell 0 (inv_d*_h[n-1] = 1 / wrap spacing) and Ez of cell 0 against the last H row/column,
# so the period is exactly the nx (ny) cells of the grid. Non-periodic axes keep the last H row/column at 0 and read
# the missing lo face of cell 0 as 0: tangential H = 0 half a cell beyond the outermost centres (PMC) on both sides.
# Field sets (all four Yee kernels): one launch steps every real field set, gridDim.z = n_sets (the host twins loop
# host_field_sets). Bloch phase: a wrapped sample of the far edge is F e^{-j k L} across the hi edge and F e^{+j k L}
# across the lo edge; per real set that is this * wrap_cos + partner * wrap_sin (hi) and this * wrap_cos - partner *
# wrap_sin (lo), wrap_sin = +sin(k L) for the real set (0), -sin(k L) for the imaginary one (1), the other set being the
# partner. A real-only engine passes set 1 = set 0, cos 1, sin 0, n_sets 1 (exact: k = 0 unchanged bit for bit).
# CPML (boundaries.CPMLSided rows, fused in the same thread): per axis a row map, the (3, n_rows) recursion b / a / bulk
# inverse spacing and psi of every set; psi = b psi + a dF inv with the curl's own difference dF, then field += sign x
# the live db / cb x psi after the Yee term, x axis before y (the former per-side passes; layer rows never wrap).
CPML_DEVICE = r"""
#define CPML_AXIS_PARAMS(x) const int* __restrict__ rm_##x, const real_t* __restrict__ cf_##x, \
    real_t* __restrict__ psi_##x, int nr_##x

__device__ __forceinline__ real_t cpml_psi_step(real_t* __restrict__ psi, int p, const real_t* __restrict__ cf, int nr,
                                                int r, real_t difference)
{
    real_t value = cf[r] * psi[p] + cf[nr + r] * difference * cf[2 * nr + r];
    psi[p] = value;
    return value;
}
"""


def host_field_sets(n_sets, set_0, set_1, wrap_sin_x, wrap_sin_y):
    """Host twins: [(set index, its arrays, partner arrays, signed wrap sin x, y)] of the sets one Yee launch steps."""
    sets = [(0, set_0, set_1, wrap_sin_x, wrap_sin_y)]
    if n_sets > 1:
        sets.append((1, set_1, set_0, -wrap_sin_x, -wrap_sin_y))
    return sets


def host_cpml_step(row_map, coefficients, psi, n_rows, s, axis, difference_of):
    """Host twins: psi of set s on one axis' layer rows updated from difference_of(grid rows) (rows along `axis` 0 / 1);
    (grid rows, new psi values) or None without layers."""
    if not n_rows:
        return None
    rows = np.flatnonzero(row_map >= 0)
    psi_rows = row_map[rows]
    b, a, inv = coefficients[:, psi_rows]
    difference = difference_of(rows)
    if axis == 0:
        b, a, inv = b[:, None], a[:, None], inv[:, None]
        value = b * psi[s, psi_rows] + a * difference * inv
        psi[s, psi_rows] = value
    else:
        value = b * psi[s][:, psi_rows] + a * difference * inv
        psi[s][:, psi_rows] = value
    return rows, value


_UPDATE_H_SOURCE = CPML_DEVICE + r"""
extern "C" __global__
void update_h_kernel(
    const real_t* ez_0, real_t* hx_0, real_t* hy_0,
    const real_t* ez_1, real_t* hx_1, real_t* hy_1,
    const real_t* __restrict__ da,
    const real_t* __restrict__ db,
    const real_t* __restrict__ inv_dx_h,
    const real_t* __restrict__ inv_dy_h,
    int nx, int ny, int periodic_x, int periodic_y, int h_uniform, int n_sets,
    real_t wrap_cos_x, real_t wrap_sin_x, real_t wrap_cos_y, real_t wrap_sin_y,
    CPML_AXIS_PARAMS(x), CPML_AXIS_PARAMS(y))
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int s = blockIdx.z;
    if (i >= nx || j >= ny || s >= n_sets) return;
    const real_t* __restrict__ ez = s ? ez_1 : ez_0;
    const real_t* __restrict__ ez_partner = s ? ez_0 : ez_1;
    real_t* __restrict__ hx = s ? hx_1 : hx_0;
    real_t* __restrict__ hy = s ? hy_1 : hy_0;
    real_t sin_x = s ? -wrap_sin_x : wrap_sin_x;
    real_t sin_y = s ? -wrap_sin_y : wrap_sin_y;
    int idx = i * ny + j;
    int hc = h_uniform ? 0 : idx;
    real_t a = da[hc];
    real_t b = db[hc];
    real_t e = ez[idx];
    int r;
    if (j < ny - 1) {
        real_t difference = ez[idx + 1] - e;
        real_t value = a * hx[idx] - b * difference * inv_dy_h[j];
        if (nr_y && (r = rm_y[j]) >= 0)   // y layers: H_x -= db psi(dEz/dy)
            value -= b * cpml_psi_step(psi_y, (s * nx + i) * nr_y + r, cf_y, nr_y, r, difference);
        hx[idx] = value;
    }
    else if (periodic_y) hx[idx] = a * hx[idx] - b
                                   * (ez[i * ny] * wrap_cos_y + ez_partner[i * ny] * sin_y - e) * inv_dy_h[j];
    if (i < nx - 1) {
        real_t difference = ez[idx + ny] - e;
        real_t value = a * hy[idx] + b * difference * inv_dx_h[i];
        if (nr_x && (r = rm_x[i]) >= 0)   // x layers: H_y += db psi(dEz/dx)
            value += b * cpml_psi_step(psi_x, (s * nr_x + r) * ny + j, cf_x, nr_x, r, difference);
        hy[idx] = value;
    }
    else if (periodic_x) hy[idx] = a * hy[idx] + b
                                   * (ez[j] * wrap_cos_x + ez_partner[j] * sin_x - e) * inv_dx_h[i];
}
"""


def _update_h_host(ez_0, hx_0, hy_0, ez_1, hx_1, hy_1, da, db, inv_dx_h, inv_dy_h, nx, ny, periodic_x, periodic_y,
                   h_uniform, n_sets, wrap_cos_x, wrap_sin_x, wrap_cos_y, wrap_sin_y,
                   rm_x, cf_x, psi_x, nr_x, rm_y, cf_y, psi_y, nr_y):
    da, db = (host_coefficient(values, h_uniform, hx_0.shape) for values in (da, db))
    for s, (ez, hx, hy), (ez_partner, _, _), sin_x, sin_y in host_field_sets(
            n_sets, (ez_0, hx_0, hy_0), (ez_1, hx_1, hy_1), wrap_sin_x, wrap_sin_y):
        hx[:, :-1] = da[:, :-1] * hx[:, :-1] - db[:, :-1] * (ez[:, 1:] - ez[:, :-1]) * inv_dy_h[:-1]
        if periodic_y:
            hx[:, -1] = da[:, -1] * hx[:, -1] - db[:, -1] * (
                ez[:, 0] * wrap_cos_y + ez_partner[:, 0] * sin_y - ez[:, -1]) * inv_dy_h[-1]
        hy[:-1] = da[:-1] * hy[:-1] + db[:-1] * (ez[1:] - ez[:-1]) * inv_dx_h[:-1, None]
        if periodic_x:
            hy[-1] = da[-1] * hy[-1] + db[-1] * (ez[0] * wrap_cos_x + ez_partner[0] * sin_x - ez[-1]) * inv_dx_h[-1]
        layer = host_cpml_step(rm_x, cf_x, psi_x, nr_x, s, 0, lambda rows: ez[rows + 1] - ez[rows])
        if layer is not None:
            rows, psi = layer
            hy[rows] += db[rows] * psi
        layer = host_cpml_step(rm_y, cf_y, psi_y, nr_y, s, 1, lambda rows: ez[:, rows + 1] - ez[:, rows])
        if layer is not None:
            rows, psi = layer
            hx[:, rows] -= db[:, rows] * psi


def _update_h_numba(numba):
    @numba.njit(parallel=True, cache=True)
    def kernel(s, ez, hx, hy, da, db, inv_dx_h, inv_dy_h, nx, ny, periodic_x, periodic_y, h_uniform, ez_partner,
               wrap_cos_x, sin_x, wrap_cos_y, sin_y, rm_x, cf_x, psi_x, nr_x, rm_y, cf_y, psi_y, nr_y):
        for prange_i in numba.prange(nx):
            i = np.int64(prange_i)   # the parfor gufunc types the prange index uint64: mixed with int64 -> float64
            for j in range(ny):
                a = da[0, 0] if h_uniform else da[i, j]
                b = db[0, 0] if h_uniform else db[i, j]
                e = ez[i, j]
                if j < ny - 1:
                    difference = ez[i, j + 1] - e
                    value = a * hx[i, j] - b * difference * inv_dy_h[j]
                    if nr_y > 0 and rm_y[j] >= 0:
                        r = rm_y[j]
                        psi = cf_y[0, r] * psi_y[s, i, r] + cf_y[1, r] * difference * cf_y[2, r]
                        psi_y[s, i, r] = psi
                        value -= b * psi
                    hx[i, j] = value
                elif periodic_y:
                    hx[i, j] = a * hx[i, j] - b * (
                        ez[i, 0] * wrap_cos_y + ez_partner[i, 0] * sin_y - e) * inv_dy_h[j]
                if i < nx - 1:
                    difference = ez[i + 1, j] - e
                    value = a * hy[i, j] + b * difference * inv_dx_h[i]
                    if nr_x > 0 and rm_x[i] >= 0:
                        r = rm_x[i]
                        psi = cf_x[0, r] * psi_x[s, r, j] + cf_x[1, r] * difference * cf_x[2, r]
                        psi_x[s, r, j] = psi
                        value += b * psi
                    hy[i, j] = value
                elif periodic_x:
                    hy[i, j] = a * hy[i, j] + b * (
                        ez[0, j] * wrap_cos_x + ez_partner[0, j] * sin_x - e) * inv_dx_h[i]

    def call(ez_0, hx_0, hy_0, ez_1, hx_1, hy_1, da, db, inv_dx_h, inv_dy_h, nx, ny, periodic_x, periodic_y, h_uniform,
             n_sets, wrap_cos_x, wrap_sin_x, wrap_cos_y, wrap_sin_y, *cpml):
        da, db = numba_coefficient(da, h_uniform), numba_coefficient(db, h_uniform)   # (1, 1): 2D (numba trap)
        for s, (ez, hx, hy), (ez_partner, _, _), sin_x, sin_y in host_field_sets(
                n_sets, (ez_0, hx_0, hy_0), (ez_1, hx_1, hy_1), wrap_sin_x, wrap_sin_y):
            kernel(s, ez, hx, hy, da, db, inv_dx_h, inv_dy_h, nx, ny, periodic_x, periodic_y, h_uniform, ez_partner,
                   wrap_cos_x, sin_x, wrap_cos_y, sin_y, *cpml)
    return call


update_h_kernel = real_raw_twin('em2d.update_h', _UPDATE_H_SOURCE, 'update_h_kernel', _update_h_host,
                                numba=_update_h_numba)


_UPDATE_E_SOURCE = CPML_DEVICE + r"""
extern "C" __global__
void update_e_kernel(
    real_t* ez_0, const real_t* hx_0, const real_t* hy_0,
    real_t* ez_1, const real_t* hx_1, const real_t* hy_1,
    const real_t* __restrict__ ca,
    const real_t* __restrict__ cb,
    const real_t* __restrict__ inv_dx_e,
    const real_t* __restrict__ inv_dy_e,
    int nx, int ny, int periodic_x, int periodic_y, int ca_uniform, int n_sets,
    real_t wrap_cos_x, real_t wrap_sin_x, real_t wrap_cos_y, real_t wrap_sin_y,
    CPML_AXIS_PARAMS(x), CPML_AXIS_PARAMS(y))
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int s = blockIdx.z;
    if (i >= nx || j >= ny || s >= n_sets) return;
    real_t* __restrict__ ez = s ? ez_1 : ez_0;
    const real_t* __restrict__ hx = s ? hx_1 : hx_0;
    const real_t* __restrict__ hy = s ? hy_1 : hy_0;
    const real_t* __restrict__ hx_partner = s ? hx_0 : hx_1;
    const real_t* __restrict__ hy_partner = s ? hy_0 : hy_1;
    real_t sin_x = s ? -wrap_sin_x : wrap_sin_x;
    real_t sin_y = s ? -wrap_sin_y : wrap_sin_y;
    int idx = i * ny + j;
    real_t d_x, d_y;   // the curl's dHy (x) and dHx (y) differences, read again by the CPML psi
    if (i >= 1)          d_x = hy[idx] - hy[idx - ny];
    else if (periodic_x) {
        int wrapped = (nx - 1) * ny + j;
        d_x = hy[idx] - (hy[wrapped] * wrap_cos_x - hy_partner[wrapped] * sin_x);
    }
    else                 d_x = hy[idx];
    real_t curl = d_x * inv_dx_e[i];
    if (j >= 1)          d_y = hx[idx] - hx[idx - 1];
    else if (periodic_y) {
        int wrapped = idx + ny - 1;
        d_y = hx[idx] - (hx[wrapped] * wrap_cos_y - hx_partner[wrapped] * sin_y);
    }
    else                 d_y = hx[idx];
    curl -= d_y * inv_dy_e[j];
    real_t c = cb[idx];
    real_t value = ca[ca_uniform ? 0 : idx] * ez[idx] + c * curl;
    int r;
    if (nr_x && (r = rm_x[i]) >= 0)   // x layers: E_z += cb psi(dHy/dx)
        value += c * cpml_psi_step(psi_x, (s * nr_x + r) * ny + j, cf_x, nr_x, r, d_x);
    if (nr_y && (r = rm_y[j]) >= 0)   // y layers: E_z -= cb psi(dHx/dy)
        value -= c * cpml_psi_step(psi_y, (s * nx + i) * nr_y + r, cf_y, nr_y, r, d_y);
    ez[idx] = value;
}
"""


def _update_e_host(ez_0, hx_0, hy_0, ez_1, hx_1, hy_1, ca, cb, inv_dx_e, inv_dy_e, nx, ny, periodic_x, periodic_y,
                   ca_uniform, n_sets, wrap_cos_x, wrap_sin_x, wrap_cos_y, wrap_sin_y,
                   rm_x, cf_x, psi_x, nr_x, rm_y, cf_y, psi_y, nr_y):
    ca = host_coefficient(ca, ca_uniform, ez_0.shape)
    for s, (ez, hx, hy), (_, hx_partner, hy_partner), sin_x, sin_y in host_field_sets(
            n_sets, (ez_0, hx_0, hy_0), (ez_1, hx_1, hy_1), wrap_sin_x, wrap_sin_y):
        curl = np.empty_like(ez)
        curl[1:] = (hy[1:] - hy[:-1]) * inv_dx_e[1:, None]
        if periodic_x:
            curl[0] = (hy[0] - (hy[-1] * wrap_cos_x - hy_partner[-1] * sin_x)) * inv_dx_e[0]
        else:
            curl[0] = hy[0] * inv_dx_e[0]
        curl[:, 1:] -= (hx[:, 1:] - hx[:, :-1]) * inv_dy_e[1:]
        if periodic_y:
            curl[:, 0] -= (hx[:, 0] - (hx[:, -1] * wrap_cos_y - hx_partner[:, -1] * sin_y)) * inv_dy_e[0]
        else:
            curl[:, 0] -= hx[:, 0] * inv_dy_e[0]
        ez *= ca
        curl *= cb
        ez += curl
        layer = host_cpml_step(rm_x, cf_x, psi_x, nr_x, s, 0, lambda rows: hy[rows] - hy[rows - 1])
        if layer is not None:
            rows, psi = layer
            ez[rows] += cb[rows] * psi
        layer = host_cpml_step(rm_y, cf_y, psi_y, nr_y, s, 1, lambda rows: hx[:, rows] - hx[:, rows - 1])
        if layer is not None:
            rows, psi = layer
            ez[:, rows] -= cb[:, rows] * psi


def _update_e_numba(numba):
    @numba.njit(parallel=True, cache=True)
    def kernel(s, ez, hx, hy, ca, cb, inv_dx_e, inv_dy_e, nx, ny, periodic_x, periodic_y, ca_uniform, hx_partner,
               hy_partner, wrap_cos_x, sin_x, wrap_cos_y, sin_y, rm_x, cf_x, psi_x, nr_x, rm_y, cf_y, psi_y, nr_y):
        for prange_i in numba.prange(nx):
            i = np.int64(prange_i)   # the parfor gufunc types the prange index uint64: mixed with int64 -> float64
            for j in range(ny):
                if i >= 1:
                    d_x = hy[i, j] - hy[i - 1, j]
                elif periodic_x:
                    d_x = hy[i, j] - (hy[nx - 1, j] * wrap_cos_x - hy_partner[nx - 1, j] * sin_x)
                else:
                    d_x = hy[i, j]
                curl = d_x * inv_dx_e[i]
                if j >= 1:
                    d_y = hx[i, j] - hx[i, j - 1]
                elif periodic_y:
                    d_y = hx[i, j] - (hx[i, ny - 1] * wrap_cos_y - hx_partner[i, ny - 1] * sin_y)
                else:
                    d_y = hx[i, j]
                curl -= d_y * inv_dy_e[j]
                c = cb[i, j]
                a = ca[0, 0] if ca_uniform else ca[i, j]
                value = a * ez[i, j] + c * curl
                if nr_x > 0 and rm_x[i] >= 0:
                    r = rm_x[i]
                    psi = cf_x[0, r] * psi_x[s, r, j] + cf_x[1, r] * d_x * cf_x[2, r]
                    psi_x[s, r, j] = psi
                    value += c * psi
                if nr_y > 0 and rm_y[j] >= 0:
                    r = rm_y[j]
                    psi = cf_y[0, r] * psi_y[s, i, r] + cf_y[1, r] * d_y * cf_y[2, r]
                    psi_y[s, i, r] = psi
                    value -= c * psi
                ez[i, j] = value

    def call(ez_0, hx_0, hy_0, ez_1, hx_1, hy_1, ca, cb, inv_dx_e, inv_dy_e, nx, ny, periodic_x, periodic_y,
             ca_uniform, n_sets, wrap_cos_x, wrap_sin_x, wrap_cos_y, wrap_sin_y, *cpml):
        ca = numba_coefficient(ca, ca_uniform)   # (1, 1): every indexed array is 2D (numba trap)
        for s, (ez, hx, hy), (_, hx_partner, hy_partner), sin_x, sin_y in host_field_sets(
                n_sets, (ez_0, hx_0, hy_0), (ez_1, hx_1, hy_1), wrap_sin_x, wrap_sin_y):
            kernel(s, ez, hx, hy, ca, cb, inv_dx_e, inv_dy_e, nx, ny, periodic_x, periodic_y, ca_uniform, hx_partner,
                   hy_partner, wrap_cos_x, sin_x, wrap_cos_y, sin_y, *cpml)
    return call


update_e_kernel = real_raw_twin('em2d.update_e', _UPDATE_E_SOURCE, 'update_e_kernel', _update_e_host,
                                numba=_update_e_numba)


def launch(nx: int, ny: int, n_sets: int = 1):
    """(grid, block) of the 2D kernels over (nx, ny); gridDim.z = n_sets field sets (the Yee kernels)."""
    bx, by, _ = _BLOCK
    grid = ((ny + bx - 1) // bx, (nx + by - 1) // by, int(n_sets))
    return grid, _BLOCK


# ---- Fused dispersive-pole / loss-accounting kernels -----------------------
# ElementwiseKernels read AND write their output args, so each pole update is
# one launch with no temporaries (the numpy twins write the same outputs in place).

# Drude ADE with J on the half steps (leap-frog of dJ/dt + gamma J = eps0 wp^2 E, like the Lorentz P update), both
# polarisations: J^{n+1/2} = c1 J^{n-1/2} + c2 E^n from the pre-update E, then E^{n+1} = E_pred - cb J^{n+1/2} after
# the Yee update (cb carries the semi-implicit sigma_e factor, so conduction and a pole on one cell stay consistent).
# Velocity form like Lorentz (DrudePole.ade_coefficients): J += damping J + drive E with damping = c1 - 1, since a
# float32 c1 ~ 1 keeps gamma dt only to ~6e-8 absolute (weakly damped metals at fine dt). Every 2D / 3D Drude kernel
# (H_z faces, em3d pole_drive_3d) uses it.
# Accurate to O((omega dt)^2); its 0D amplification determinant c1 <= 1 is necessary, not sufficient (trace 2 -
# (wp dt)^2 / eps_inf): the alternating (z = -1) mode needs eps_inf mu_r >= (C0 dt)^2 (1/dx^2 + 1/dy^2) + mu_r (wp
# dt)^2 / 4 per cell, for any gamma and sigma_e (EMPhysics._check_courant_stability). (A J update from the predictor E^{n+1} corrected with dt /
# (2 eps) (J^{n+1} + J^n) has determinant c1 + c2 dt / (2 eps) instead and grows whenever wp^2 dt > 2 eps_inf gamma.)
# E_z sums every pole's J^{n+1/2} into jz_total, which the correction, the J.E loss and state()['jz_total'] read;
# runs on the pole's bounding box, mask and PEC keep folded into the drive array (damping scalar).
def _drude_j_update_total_host(damping, drive, ez, jz, jz_total):
    jz += damping * jz + drive * ez
    jz_total += jz


drude_j_update_total = twin('em2d.drude_j_update_total', cp.ElementwiseKernel(
    'T damping, T drive, T ez',
    'T jz, T jz_total',
    '''
    jz += damping * jz + drive * ez;
    jz_total += jz;
    ''',
    'drude_j_update_total'), _drude_j_update_total_host)


# Single Drude pole (its box is the whole Drude union box): jz_total = jz, so no zero fill precedes it.
def _drude_j_update_store_host(damping, drive, ez, jz, jz_total):
    jz += damping * jz + drive * ez
    jz_total[...] = jz


drude_j_update_store = twin('em2d.drude_j_update_store', cp.ElementwiseKernel(
    'T damping, T drive, T ez',
    'T jz, T jz_total',
    '''
    jz += damping * jz + drive * ez;
    jz_total = jz;
    ''',
    'drude_j_update_store'), _drude_j_update_store_host)


# Pole loss in dissipation form (both engines, both pole kinds; em3d still counts the J.E work). For the velocity-form
# step x+ = x- + d x- (- r P^n) + D E^n (Drude x = J^{n+1/2}, D = drive; Lorentz x = dp^{n+1/2} = P^{n+1} - P^n), the exact
# discrete identity, for any rounded d and D,
#   E^n xbar = (1 + d / 2) (x+^2 - x-^2) / (2 D) [+ (r / D) P^n xbar] + (-d / D) xbar^2,   xbar = (x+ + x-) / 2,
# splits the work E^n xbar (Drude x dt, Lorentz x per step = J.E dt) into stored kinetic / restoring energy (telescoping
# sums) and the dissipation (-d / D) xbar^2 = gamma J^2 / (eps0 wp^2) dt (Drude), gamma (dP/dt)^2 / (eps0 delta_eps w0^2)
# dt (Lorentz). Counting only the dissipation keeps stored polarisation energy out of the heat over any window, and its
# steady cw cycle mean equals that of the work (the discrete Im chi loss). loss_factor = -d dt (Drude energy [J/m^3]),
# -d (Lorentz energy), -d (hz Drude power [W/m^3]), -d / dt (hz Lorentz power); D = the cell / face drive (0 off the pole:
# no loss there). One launch with the pole update (x- held in a register).
def _add_pole_dissipation_host(loss_factor, drive, previous, current, q):
    """q += loss_factor xbar^2 / drive where drive != 0 (numpy twins of the fused loss variants)."""
    mean = 0.5 * (previous + current)
    nonzero = drive != 0
    loss = loss_factor * mean * mean / np.where(nonzero, drive, 1)
    q += np.where(nonzero, loss, 0).astype(q.dtype, copy=False)


_DISSIPATION_LINE = ('T mean = (T)0.5 * (previous + {current});\n'
                     'if (drive_cell != (T)0) q += ({q_type})(loss_factor * mean * mean / drive_cell);')


def _drude_j_update_total_loss_host(damping, drive, loss_factor, ez, jz, jz_total, q):
    previous = jz.copy()
    _drude_j_update_total_host(damping, drive, ez, jz, jz_total)
    _add_pole_dissipation_host(loss_factor, drive, previous, jz, q)


drude_j_update_total_loss = twin('em2d.drude_j_update_total_loss', cp.ElementwiseKernel(
    'T damping, T drive, T loss_factor, T ez',
    'T jz, T jz_total, float32 q',
    'T previous = jz;\nT drive_cell = drive;\njz += damping * jz + drive * ez;\njz_total += jz;\n'
    + _DISSIPATION_LINE.format(current='jz', q_type='float'),
    'drude_j_update_total_loss'), _drude_j_update_total_loss_host)


def _drude_j_update_store_loss_host(damping, drive, loss_factor, ez, jz, jz_total, q):
    previous = jz.copy()
    _drude_j_update_store_host(damping, drive, ez, jz, jz_total)
    _add_pole_dissipation_host(loss_factor, drive, previous, jz, q)


drude_j_update_store_loss = twin('em2d.drude_j_update_store_loss', cp.ElementwiseKernel(
    'T damping, T drive, T loss_factor, T ez',
    'T jz, T jz_total, float32 q',
    'T previous = jz;\nT drive_cell = drive;\njz += damping * jz + drive * ez;\njz_total = jz;\n'
    + _DISSIPATION_LINE.format(current='jz', q_type='float'),
    'drude_j_update_store_loss'), _drude_j_update_store_loss_host)


# Shared with the H_z engine (per face box there, with the summed jz_total on cells here) and em3d.
def _drude_e_correction_host(current, cb, e):
    e -= cb * current


drude_e_correction = twin('em2d.drude_e_correction', cp.ElementwiseKernel(
    'T current, T cb',
    'T e',
    'e -= cb * current',
    'drude_e_correction'), _drude_e_correction_host)


# Lorentz ADE in velocity form (LorentzPole.ade_coefficients): dp = P^n - P^{n-1} becomes P^{n+1} - P^n, then
# P^{n+1} = P^n + dp. The textbook a1 P^n + a2 P^{n-1} keeps the restoring term only in 1 - a1 - a2 = w0^2 dt^2 /
# denom, which float32 a1 ~ 2 rounds by ~1e-3 for IR / phonon poles (w0 dt ~ 1e-2); here restoring is its own factor.
def _lorentz_p_update_host(damping, restoring, drive, ez, pz, dpz):
    dpz += damping * dpz - restoring * pz + drive * ez
    pz += dpz


lorentz_p_update = twin('em2d.lorentz_p_update', cp.ElementwiseKernel(
    'T damping, T restoring, T drive, T ez',
    'T pz, T dpz',
    '''
    dpz += damping * dpz - restoring * pz + drive * ez;
    pz += dpz;
    ''',
    'lorentz_p_update'), _lorentz_p_update_host)


# + the Lorentz dissipation (-d / D) dpbar^2 [J/m^3] into q (loss_factor = -damping; pole dissipation comment above).
def _lorentz_p_update_loss_host(damping, restoring, drive, loss_factor, ez, pz, dpz, q):
    previous = dpz.copy()
    _lorentz_p_update_host(damping, restoring, drive, ez, pz, dpz)
    _add_pole_dissipation_host(loss_factor, drive, previous, dpz, q)


lorentz_p_update_loss = twin('em2d.lorentz_p_update_loss', cp.ElementwiseKernel(
    'T damping, T restoring, T drive, T loss_factor, T ez',
    'T pz, T dpz, float32 q',
    'T previous = dpz;\nT drive_cell = drive;\ndpz += damping * dpz - restoring * pz + drive * ez;\npz += dpz;\n'
    + _DISSIPATION_LINE.format(current='dpz', q_type='float'),
    'lorentz_p_update_loss'), _lorentz_p_update_loss_host)


# Lorentz E correction E^{n+1} = E_pred - (cb / dt) (P^{n+1} - P^n): from eps dE/dt + sigma_e E + dP/dt = curl H with
# the same semi-implicit sigma_e factor as the Yee update (cb / dt = 1 / (eps (1 + k))), so a lossy cell keeps chi.
# dp = P^{n+1} - P^n straight from lorentz_p_update (no float32 difference of two P buffers).
def _lorentz_e_correction_host(dp, cb, inv_dt, e):
    e -= cb * inv_dt * dp


lorentz_e_correction = twin('em2d.lorentz_e_correction', cp.ElementwiseKernel(
    'T dp, T cb, T inv_dt',
    'T e',
    'e -= cb * inv_dt * dp',
    'lorentz_e_correction'), _lorentz_e_correction_host)


# Ohmic sigma (E^{n+1})^2 dt on the bounding box of the sigma_e > 0 cells (float32 sigma_e, q). Not time-centred: the
# semi-implicit update dissipates sigma ((E^n + E^{n+1}) / 2)^2 dt, so a cw cell counts 1 / cos^2(omega dt / 2), i.e.
# + tan^2(omega dt / 2) (~1 % at omega dt 0.2) too much; centring needs an E^n copy on the box (hz q_accum_hz likewise).
# (Poles count their dissipation form at the pole update: no E^{n+1} pole half exists any more.)
def _q_accum_ohmic_host(sigma, ez, dt, q):
    q += dt * sigma * ez * ez


q_accum_ohmic = twin('em2d.q_accum_ohmic', cp.ElementwiseKernel(
    'float32 sigma, T ez, T dt',
    'float32 q',
    'q += (float)(dt * sigma * ez * ez)',
    'q_accum_ohmic'), _q_accum_ohmic_host)


# PEC keep after injection (both engines, every E component): field *= keep on the PEC box view, the field an output
# only (an in-place ufunc with out= aliasing its input may copy it in cupy: an allocation inside a step graph capture).
def _pec_keep_host(keep, field):
    np.multiply(field, keep, out=field)


pec_keep = twin('em2d.pec_keep', cp.ElementwiseKernel(
    'bool keep',
    'T field',
    'field = field * (T)keep',
    'pec_keep'), _pec_keep_host)


# Semi-implicit cell coefficients of eps dE/dt = curl H - sigma E - J: eps = eps_r eps0 [F/m], k = sigma dt / (2 eps),
# ca = (1 - k) / (1 + k), cb = (dt / eps) / (1 + k) (also the Drude and Lorentz correction factor). float32 material
# arrays, coefficients and scalars in T (the twin lifts the materials first: numpy keeps float32 arrays float32 with a
# float64 scalar).
def _e_coefficients_host(sigma, eps_r, dt, eps0, ca, cb):
    eps = eps_r.astype(ca.dtype, copy=False) * eps0
    k = sigma.astype(ca.dtype, copy=False) * dt / (2.0 * eps)
    denom = 1.0 + k
    ca[...] = (1.0 - k) / denom
    cb[...] = (dt / eps) / denom


e_coefficients = twin('em2d.e_coefficients', cp.ElementwiseKernel(
    'float32 sigma, float32 eps_r, T dt, T eps0',
    'T ca, T cb',
    '''
    T eps = eps_r * eps0;
    T k = sigma * dt / ((T)2 * eps);
    T denom = (T)1 + k;
    ca = ((T)1 - k) / denom;
    cb = (dt / eps) / denom;
    ''',
    'e_coefficients'), _e_coefficients_host)


# cb alone (the engine keeps ca uniform at 1 while sigma_e is 0 everywhere): the cb of e_coefficients, same arithmetic
# (bit for bit; at sigma 0 the division by denom = 1 is exact).
def _cb_coefficients_host(sigma, eps_r, dt, eps0, cb):
    eps = eps_r.astype(cb.dtype, copy=False) * eps0
    k = sigma.astype(cb.dtype, copy=False) * dt / (2.0 * eps)
    cb[...] = (dt / eps) / (1.0 + k)


cb_coefficients = twin('em2d.cb_coefficients', cp.ElementwiseKernel(
    'float32 sigma, float32 eps_r, T dt, T eps0',
    'T cb',
    '''
    T eps = eps_r * eps0;
    T k = sigma * dt / ((T)2 * eps);
    T denom = (T)1 + k;
    cb = (dt / eps) / denom;
    ''',
    'cb_coefficients'), _cb_coefficients_host)


def _h_coefficients_host(sigma_m, mu_r, dt, mu0, da, db):
    mu = mu_r.astype(da.dtype, copy=False) * mu0
    k = sigma_m.astype(da.dtype, copy=False) * dt / (2.0 * mu)
    denom = 1.0 + k
    da[...] = (1.0 - k) / denom
    db[...] = (dt / mu) / denom


h_coefficients = twin('em2d.h_coefficients', cp.ElementwiseKernel(
    'float32 sigma_m, float32 mu_r, T dt, T mu0',
    'T da, T db',
    '''
    T mu = mu_r * mu0;
    T k = sigma_m * dt / ((T)2 * mu);
    T denom = (T)1 + k;
    da = ((T)1 - k) / denom;
    db = (dt / mu) / denom;
    ''',
    'h_coefficients'), _h_coefficients_host)
