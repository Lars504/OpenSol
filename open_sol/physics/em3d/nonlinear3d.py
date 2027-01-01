"""Nonlinear media of em_fdtd_3d (time domain): instantaneous isotropic Kerr response, two-photon absorption (TPA) and
the free carriers it creates (absorption FCA, index drop FCD), as one implicit E correction on the media's box after
the linear update; kernels (core.kernels twins) and the NonlinearMedia3D state."""
# Medium (SI parameters and factors: em.solvers.fdtd_nonlinear.nonlinear_cell_coefficients, shared with the 2D types):
#   P = eps0 (chi3 |E|^2 + fcd n0 N) E,  J = (c_tpa |E|^2 + fca n0 N) E,  |E|^2 = Ex^2 + Ey^2 + Ez^2 (the real field),
#   chi3 = (4/3) eps0 c n0^2 n2,  c_tpa = (2/3) beta (n0 c eps0)^2,  dN/dt = c_tpa |E|^4 / (2 hbar omega) - N / tau.
# Factors: E = A cos(omega t) has <E^3 at omega> = (3/4) A^3, so dn = (3/4) chi3 A^2 / (2 n0) = n2 I with I = n0 c eps0
# A^2 / 2; <E^4> = (3/8) A^4, so <J E> = (3/8) c_tpa A^4 = beta I^2. A circular wave of the same intensity has a
# constant |E|^2 = A^2 / 2: both effects are 2/3 of the linear one (the isotropic electronic response). The cubic
# anisotropy of a crystal and a delayed (Raman) part are not modelled.
#
# Grid: E components sit on different faces, so the intensity is formed per cell, I_c = sum_i (E_i,hi^2 + E_i,lo^2) / 2
# over the cell's six faces. With cell volumes V_c, face dual volumes V_f = (V_a + V_b) / 2 and the face shares w_a =
# V_a / (2 V_f), w_b (yee_grid.face_shares), the electric energy
#   U = sum_f V_f eps0 eps_f E_f^2 / 2 + sum_c V_c eps0 (chi3_c I_c^2 / 4 + fcd n0 N_c I_c / 2)
# has the gradient dU/dE_f = V_f eps0 (eps_f + K_f) E_f, K_f = w_a K_a + w_b K_b, K_c = chi3_c I_c + fcd n0 N_c, the
# polarisation used here. So D_f = eps0 (eps_f + K_f) E_f is the derivative of an energy: the lossless semi-discrete
# system is Hamiltonian, and leap-frog (D and B half a step apart, E a function of D) is the symplectic Stoermer-Verlet
# scheme: U + the H energy oscillates by O((omega dt)^2) of the nonlinear part and does not drift. TPA / FCA: J_f = G_f
# m_f, m = (E^n + E^{n+1}) / 2, G_c = c_tpa M_c + fca n0 N_c, M_c = the cell sum of m^2 as I_c; its work sum_f V_f J_f
# m_f = sum_c V_c G_c M_c >= 0 exactly: the cell value G_c M_c goes into q_accum.
#   An interface face gets the share of the medium (first order for the normal component, as the linear eps of the
# engine; subpixel smoothing does not touch the nonlinear part); a face on a conductor half the response of the cell.
#
# Step: the linear update (Yee, CPML, poles, sources, mirror rows) gives E_lin. With s = cb eps0 / dt, h = cb G_f / 2:
#   E + s p(E) + h (E + E^n) = E_lin + s p^n = rhs,  p = P / eps0.
# p^n is stored, not formed again from E^n: D advances by exactly dt curl H whatever is left of the iteration, so an
# iteration error never accumulates. SWEEPS passes of (cells: K_c, G_c from the present E; faces: one Newton step with
# the slope K_f + 2 (w_a chi3_a + w_b chi3_b) E^2, exact for a smooth field along one axis); the error of p left is ~
# (strength)^SWEEPS (omega dt) x strength, strength = chi3 |E|^2 / eps, checked against STRENGTH_LIMIT. Faces without a
# medium keep E_lin bit for bit.
#
# Time step: the wave speed follows dD/dE >= eps0 (eps + K) for K >= 0, so a rise of the index (n2 > 0) never narrows
# the Courant limit. For n2 < 0 and FCD the smallest slope is eps + 3 K: it must stay above mu_r-weighted (C0 dt)^2
# sum(1/d^2) (+ the pole term), checked every CHECK_STEPS steps together with finite fields.
import math

import numpy as np

from ...core.backend import array_module_of, cp
from ...core.constants import C0, DTYPE, EPS0
from ...core.kernels import raw_twin
from ...core.model_check import model_check_of
from ..em.solvers.fdtd_nonlinear import nonlinear_cell_coefficients
from .boundaries3d import mirror_planes
from ..em.materials import AxisPole
from .kernels3d import _PREAMBLE, _box_of, _cached_face_coefficients, _row_shape, launch

SWEEPS = 2               # cell + face passes per step (header)
CHECK_STEPS = 64         # steps between two checks of the field and the size of the response (two device reads)
STRENGTH_LIMIT = 0.2     # largest chi3 |E|^2 / eps_r of a run without a model_check refusal
_HALF = np.float32(0.5)
_TWO = np.float32(2.0)

# Box arrays are indexed b = (i by + j) bz + k; the box starts one cell below the media (or spans a periodic axis), so
# every face of a medium cell is a box face. lower_index / upper_index give the neighbour of a box index along one axis:
# wrapped where the box spans a periodic axis, -1 = none; the hi partner of the last face of an open grid is the cell
# itself (yee_grid.face_partner).
_BOX_PREAMBLE = _PREAMBLE + r"""
#define BOX_PARAMS int i0, int j0, int k0, int bx, int by, int bz, int nx, int ny, int nz, int px, int py, int pz
#define BOX_INDICES \
    int k = blockIdx.x * blockDim.x + threadIdx.x; \
    int j = blockIdx.y * blockDim.y + threadIdx.y; \
    int i = blockIdx.z * blockDim.z + threadIdx.z; \
    if (i >= bx || j >= by || k >= bz) return; \
    idx_t g = ((idx_t)(i0 + i) * ny + (j0 + j)) * nz + (k0 + k); \
    idx_t b = ((idx_t)i * by + j) * bz + k; \
    int at[3] = {i, j, k}, origin[3] = {i0, j0, k0}, extent[3] = {bx, by, bz}; \
    int open_end[3] = {!px && i0 + bx == nx, !py && j0 + by == ny, !pz && k0 + bz == nz}; \
    int wraps[3] = {px && bx == nx, py && by == ny, pz && bz == nz}; \
    idx_t gs[3] = {(idx_t)ny * nz, (idx_t)nz, (idx_t)1}, bs[3] = {(idx_t)by * bz, (idx_t)bz, (idx_t)1};

__device__ __forceinline__ bool lower_step(int at, int extent, int wraps, idx_t* steps)
{
    if (at > 0) { *steps = -1; return true; }
    *steps = extent - 1;
    return wraps;
}

__device__ __forceinline__ bool upper_step(int at, int extent, int wraps, int open_end, idx_t* steps)
{
    if (at + 1 < extent) { *steps = 1; return true; }
    *steps = wraps ? -(idx_t)(extent - 1) : (idx_t)0;
    return wraps || open_end;
}
"""

_BEGIN_SOURCE = _BOX_PREAMBLE + r"""
extern "C" __global__
void nonlinear_begin_3d(
    float* __restrict__ ox, float* __restrict__ oy, float* __restrict__ oz, double* __restrict__ density,
    const float* __restrict__ ex, const float* __restrict__ ey, const float* __restrict__ ez,
    const float* __restrict__ tpa, const float* __restrict__ pair, const float* __restrict__ dt_tau,
    BOX_PARAMS, double dt, int carriers)
{
    BOX_INDICES
    const float* e[3] = {ex, ey, ez};
    ox[b] = ex[g];
    oy[b] = ey[g];
    oz[b] = ez[g];
    if (!carriers) return;
    double decay = 1.0 + (double)dt_tau[b], generation = 0.0;
    if (tpa[b] != 0.0f && pair[b] != 0.0f) {
        float intensity = 0.0f;
        for (int c = 0; c < 3; ++c) {
            idx_t steps;
            float hi = e[c][g];
            float lo = lower_step(at[c], extent[c], wraps[c], &steps) ? e[c][g + steps * gs[c]] : 0.0f;
            intensity += 0.5f * (hi * hi + lo * lo);
        }
        generation = (double)pair[b] * (double)tpa[b] * (double)intensity * (double)intensity;
    }
    density[b] = (density[b] + dt * generation) / decay;
}
"""

_RHS_SOURCE = _BOX_PREAMBLE + r"""
extern "C" __global__
void nonlinear_rhs_3d(
    float* __restrict__ p0, float* __restrict__ p1, float* __restrict__ p2,
    const float* __restrict__ ex, const float* __restrict__ ey, const float* __restrict__ ez,
    const mat_t* __restrict__ mat, const float* __restrict__ t_ex, const float* __restrict__ t_ey,
    const float* __restrict__ t_ez, const float* __restrict__ t_sig, FACE_PARAMS,
    const float* __restrict__ wlx, const float* __restrict__ wux,
    const float* __restrict__ wly, const float* __restrict__ wuy,
    const float* __restrict__ wlz, const float* __restrict__ wuz, BOX_PARAMS, float dt, float eps0_inv_dt)
{
    BOX_INDICES
    const float* e[3] = {ex, ey, ez};
    float* p[3] = {p0, p1, p2};
    for (int c = 0; c < 3; ++c) {
        float state = p[c][b], field = e[c][g];
        if (state != 0.0f) {
            float ca, cb;
            component_coefficients(c, i0 + i, j0 + j, k0 + k, g, nx, ny, nz, px, py, pz, mat, t_ex, t_ey, t_ez, t_sig,
                                   FACE_ARGS, wlx, wux, wly, wuy, wlz, wuz, dt, &ca, &cb);
            field += cb * eps0_inv_dt * state;
        }
        p[c][b] = field;
    }
}
"""

_CELLS_SOURCE = _BOX_PREAMBLE + r"""
extern "C" __global__
void nonlinear_cells_3d(
    float* __restrict__ index, float* __restrict__ conductivity,
    const float* __restrict__ ex, const float* __restrict__ ey, const float* __restrict__ ez,
    const float* __restrict__ ox, const float* __restrict__ oy, const float* __restrict__ oz,
    const float* __restrict__ chi3, const float* __restrict__ tpa, const float* __restrict__ fca,
    const float* __restrict__ fcd, const double* __restrict__ density, BOX_PARAMS, int lossy, int carriers)
{
    BOX_INDICES
    float kerr = chi3[b], absorption = lossy ? tpa[b] : 0.0f;
    if (kerr == 0.0f && absorption == 0.0f) {
        index[b] = 0.0f;
        if (lossy) conductivity[b] = 0.0f;
        return;
    }
    const float* e[3] = {ex, ey, ez};
    const float* o[3] = {ox, oy, oz};
    float intensity = 0.0f, centred = 0.0f;
    for (int c = 0; c < 3; ++c) {
        idx_t steps;
        bool found = lower_step(at[c], extent[c], wraps[c], &steps);
        float hi = e[c][g], lo = found ? e[c][g + steps * gs[c]] : 0.0f;
        intensity += 0.5f * (hi * hi + lo * lo);
        if (lossy) {
            hi = 0.5f * (hi + o[c][b]);
            lo = found ? 0.5f * (lo + o[c][b + steps * bs[c]]) : 0.0f;
            centred += 0.5f * (hi * hi + lo * lo);
        }
    }
    float change = kerr * intensity;
    if (lossy) {
        float sigma = absorption * centred;
        if (carriers) {
            change += (float)((double)fcd[b] * density[b]);
            sigma += (float)((double)fca[b] * density[b]);
        }
        conductivity[b] = sigma;
    }
    index[b] = change;
}
"""

_FACES_SOURCE = _BOX_PREAMBLE + r"""
extern "C" __global__
void nonlinear_faces_3d(
    float* __restrict__ ex, float* __restrict__ ey, float* __restrict__ ez,
    float* __restrict__ p0, float* __restrict__ p1, float* __restrict__ p2,
    const float* __restrict__ ox, const float* __restrict__ oy, const float* __restrict__ oz,
    const float* __restrict__ index, const float* __restrict__ conductivity, const float* __restrict__ chi3,
    const mat_t* __restrict__ mat, const float* __restrict__ t_ex, const float* __restrict__ t_ey,
    const float* __restrict__ t_ez, const float* __restrict__ t_sig, FACE_PARAMS,
    const float* __restrict__ wlx, const float* __restrict__ wux,
    const float* __restrict__ wly, const float* __restrict__ wuy,
    const float* __restrict__ wlz, const float* __restrict__ wuz, BOX_PARAMS, float dt, float eps0_inv_dt, int lossy,
    int last)
{
    BOX_INDICES
    float* e[3] = {ex, ey, ez};
    float* p[3] = {p0, p1, p2};
    const float* o[3] = {ox, oy, oz};
    const float* wl[3] = {wlx, wly, wlz};
    const float* wu[3] = {wux, wuy, wuz};
    for (int c = 0; c < 3; ++c) {
        idx_t steps;
        bool found = upper_step(at[c], extent[c], wraps[c], open_end[c], &steps);
        idx_t partner = b + steps * bs[c];
        float own = wl[c][origin[c] + at[c]], other = found ? wu[c][origin[c] + at[c]] : 0.0f;
        float change = own * index[b] + other * index[partner];
        float slope = own * chi3[b] + other * chi3[partner];
        float sigma = lossy ? own * conductivity[b] + other * conductivity[partner] : 0.0f;
        float rhs = p[c][b], x = e[c][g];
        if (change == 0.0f && slope == 0.0f && sigma == 0.0f) {   // no medium at this face
            e[c][g] = rhs;
            if (last) p[c][b] = 0.0f;
            continue;
        }
        float ca, cb;
        component_coefficients(c, i0 + i, j0 + j, k0 + k, g, nx, ny, nz, px, py, pz, mat, t_ex, t_ey, t_ez, t_sig,
                               FACE_ARGS, wlx, wux, wly, wuy, wlz, wuz, dt, &ca, &cb);
        float s = cb * eps0_inv_dt, half_loss = 0.5f * cb * sigma, before = lossy ? o[c][b] : 0.0f;
        slope = change + 2.0f * slope * x * x;
        float step = -((x - rhs) + s * change * x + half_loss * (x + before)) / (1.0f + s * slope + half_loss);
        e[c][g] = x + step;
        if (last) p[c][b] = change * x + slope * step;
    }
}
"""

_LOSS_SOURCE = _BOX_PREAMBLE + r"""
extern "C" __global__
void nonlinear_loss_3d(
    float* __restrict__ q, const float* __restrict__ ex, const float* __restrict__ ey, const float* __restrict__ ez,
    const float* __restrict__ ox, const float* __restrict__ oy, const float* __restrict__ oz,
    const float* __restrict__ conductivity, BOX_PARAMS, int qi, int qj, int qk, int qx, int qy, int qz, float dt)
{
    BOX_INDICES
    float sigma = conductivity[b];
    int a0 = i0 + i - qi, a1 = j0 + j - qj, a2 = k0 + k - qk;
    if (sigma == 0.0f || a0 < 0 || a1 < 0 || a2 < 0 || a0 >= qx || a1 >= qy || a2 >= qz) return;
    const float* e[3] = {ex, ey, ez};
    const float* o[3] = {ox, oy, oz};
    float centred = 0.0f;
    for (int c = 0; c < 3; ++c) {
        idx_t steps;
        bool found = lower_step(at[c], extent[c], wraps[c], &steps);
        float hi = 0.5f * (e[c][g] + o[c][b]);
        float lo = found ? 0.5f * (e[c][g + steps * gs[c]] + o[c][b + steps * bs[c]]) : 0.0f;
        centred += 0.5f * (hi * hi + lo * lo);
    }
    q[((idx_t)a0 * qy + a1) * qz + a2] += dt * sigma * centred;
}
"""


# ---- numpy twins: whole-box passes of the kernels above ----
def _host_box(box_ints):
    """(origin, extents, grid counts, wraps per axis, periodic flags) of the BOX_PARAMS."""
    values = [int(value) for value in box_ints]
    origin, extents, counts, periodic = values[:3], values[3:6], values[6:9], values[9:12]
    wraps = [bool(flag) and extent == count for flag, extent, count in zip(periodic, extents, counts)]
    return origin, extents, counts, wraps, periodic


def lower_values(values, axis, wraps):
    """values of the lo neighbour along axis (0 below the box, the last row where it wraps)."""
    out = np.zeros_like(values)
    target, source = [slice(None)] * 3, [slice(None)] * 3
    target[axis], source[axis] = slice(1, None), slice(0, -1)
    out[tuple(target)] = values[tuple(source)]
    if wraps:
        target[axis], source[axis] = slice(0, 1), slice(-1, None)
        out[tuple(target)] = values[tuple(source)]
    return out


def upper_values(values, axis, wraps, open_end):
    """values of the hi neighbour along axis (wrapped, the row itself on the last row of an open grid, else 0)."""
    out = array_module_of(values).zeros_like(values)
    target, source = [slice(None)] * 3, [slice(None)] * 3
    target[axis], source[axis] = slice(0, -1), slice(1, None)
    out[tuple(target)] = values[tuple(source)]
    if wraps or open_end:
        target[axis], source[axis] = slice(-1, None), slice(0, 1) if wraps else slice(-1, None)
        out[tuple(target)] = values[tuple(source)]
    return out


def _cell_squares(fields, wraps):
    """float32 I_c = sum_i (F_hi^2 + F_lo^2) / 2 of three box-shaped face arrays."""
    total = np.zeros(fields[0].shape, dtype=np.float32)
    for axis, field in enumerate(fields):
        square = field * field
        total += _HALF * (square + lower_values(square, axis, wraps[axis]))
    return total


def _begin_host(ox, oy, oz, density, ex, ey, ez, tpa, pair, dt_tau, *rest):
    box_ints, (dt, carriers) = rest[:12], rest[12:]
    origin, extents, _, wraps, _ = _host_box(box_ints)
    box = _box_of(origin, extents)
    for old, field in zip((ox, oy, oz), (ex, ey, ez)):
        old[...] = field[box]
    if not int(carriers):
        return
    intensity = _cell_squares((ox, oy, oz), wraps).astype(np.float64)
    density += float(dt) * pair.astype(np.float64) * tpa * intensity * intensity
    density /= 1.0 + dt_tau.astype(np.float64)


def _face_cb(comp, materials, shares, origin, extents, periodic, dt):
    mat, t_ex, t_ey, t_ez, t_sig, fid, t_face, use_face = materials
    return _cached_face_coefficients(mat, (t_ex, t_ey, t_ez)[comp], t_sig, fid, t_face, use_face, comp, origin,
                                     extents, *shares[comp], periodic[comp], dt)[1]


def _rhs_host(p0, p1, p2, ex, ey, ez, *rest):
    materials, shares, box_ints, (dt, eps0_inv_dt) = rest[:8], rest[8:14], rest[14:26], rest[26:]
    origin, extents, _, _, periodic = _host_box(box_ints)
    shares = (shares[0:2], shares[2:4], shares[4:6])
    box = _box_of(origin, extents)
    for comp, (state, field) in enumerate(zip((p0, p1, p2), (ex, ey, ez))):
        state *= _face_cb(comp, materials, shares, origin, extents, periodic, dt) * eps0_inv_dt
        state += field[box]


def _cells_host(index, conductivity, ex, ey, ez, ox, oy, oz, chi3, tpa, fca, fcd, density, *rest):
    box_ints, (lossy, carriers) = rest[:12], rest[12:]
    origin, extents, _, wraps, _ = _host_box(box_ints)
    box = _box_of(origin, extents)
    fields = [field[box] for field in (ex, ey, ez)]
    np.multiply(chi3, _cell_squares(fields, wraps), out=index)
    if not int(lossy):
        return
    centred = [_HALF * (field + old) for field, old in zip(fields, (ox, oy, oz))]
    np.multiply(tpa, _cell_squares(centred, wraps), out=conductivity)
    if int(carriers):
        index += (fcd * density).astype(np.float32)
        conductivity += (fca * density).astype(np.float32)


def _faces_host(ex, ey, ez, p0, p1, p2, ox, oy, oz, index, conductivity, chi3, *rest):
    materials, shares, box_ints = rest[:8], rest[8:14], rest[14:26]
    dt, eps0_inv_dt, lossy, last = rest[26:]
    origin, extents, counts, wraps, periodic = _host_box(box_ints)
    shares = (shares[0:2], shares[2:4], shares[4:6])
    box = _box_of(origin, extents)
    for comp, (field, state, old) in enumerate(zip((ex, ey, ez), (p0, p1, p2), (ox, oy, oz))):
        rows = box[comp]
        own, other = (share[rows].reshape(_row_shape(comp)) for share in shares[comp])
        open_end = rows.stop == counts[comp] and not periodic[comp]

        def on_faces(values):
            return own * values + other * upper_values(values, comp, wraps[comp], open_end)
        change, slope = on_faces(index), on_faces(chi3)
        x = field[box]
        s = _face_cb(comp, materials, shares, origin, extents, periodic, dt)   # cb
        half_loss, before = np.float32(0.0), np.float32(0.0)
        if int(lossy):
            half_loss, before = _HALF * s * on_faces(conductivity), old
        s = s * eps0_inv_dt
        slope = change + _TWO * slope * x * x
        step = -((x - state) + s * change * x + half_loss * (x + before)) / (np.float32(1.0) + s * slope + half_loss)
        if int(last):
            state[...] = change * x + slope * step
        field[box] = x + step


def _loss_host(q, ex, ey, ez, ox, oy, oz, conductivity, *rest):
    box_ints, q_ints, dt = rest[:12], [int(value) for value in rest[12:18]], rest[18]
    origin, extents, _, wraps, _ = _host_box(box_ints)
    box = _box_of(origin, extents)
    centred = [_HALF * (field[box] + old) for field, old in zip((ex, ey, ez), (ox, oy, oz))]
    work = dt * conductivity * _cell_squares(centred, wraps)
    lower = [max(start, q_start) for start, q_start in zip(origin, q_ints[:3])]
    upper = [min(start + count, q_start + q_count)
             for start, count, q_start, q_count in zip(origin, extents, q_ints[:3], q_ints[3:])]
    if all(stop > start for start, stop in zip(lower, upper)):
        target = tuple(slice(start - q_start, stop - q_start)
                       for start, stop, q_start in zip(lower, upper, q_ints[:3]))
        q[target] += work[tuple(slice(start - own, stop - own) for start, stop, own in zip(lower, upper, origin))]


nonlinear_begin_3d = raw_twin('em3d.nonlinear_begin', cp.RawKernel(_BEGIN_SOURCE, 'nonlinear_begin_3d'), _begin_host)
nonlinear_rhs_3d = raw_twin('em3d.nonlinear_rhs', cp.RawKernel(_RHS_SOURCE, 'nonlinear_rhs_3d'), _rhs_host)
nonlinear_cells_3d = raw_twin('em3d.nonlinear_cells', cp.RawKernel(_CELLS_SOURCE, 'nonlinear_cells_3d'), _cells_host)
nonlinear_faces_3d = raw_twin('em3d.nonlinear_faces', cp.RawKernel(_FACES_SOURCE, 'nonlinear_faces_3d'), _faces_host)
nonlinear_loss_3d = raw_twin('em3d.nonlinear_loss', cp.RawKernel(_LOSS_SOURCE, 'nonlinear_loss_3d'), _loss_host)


# ---- shared region helpers (gain3d too) ----
def crop_mask(mask, xp):
    """(window slices, cropped bool copy) of the bounding box of a full-grid bool mask; None for an empty one."""
    window = []
    for axis in range(3):
        rows = xp.flatnonzero(mask.any(axis=tuple(other for other in range(3) if other != axis)))
        if rows.size == 0:
            return None
        window.append(slice(int(rows[0]), int(rows[-1]) + 1))
    return tuple(window), mask[tuple(window)].copy()


def mirror_cell_rows(engine, box):
    """[(ghost row, inner row)] index tuples of a box's cell arrays at the mirror planes inside it: a ghost cell takes
    the value of its image (the plane's normal E of an antisymmetric face reads both)."""
    pairs = []
    for axis, _, ghost, inner, _ in mirror_planes(engine.config, engine.domain.physical_window()):
        rows = [row - box[axis].start for row in (ghost, inner)]
        if all(0 <= row < box[axis].stop - box[axis].start for row in rows):
            pairs.append(tuple(tuple(row if other == axis else slice(None) for other in range(3)) for row in rows))
    return pairs


def check_medium(engine, mask, what):
    """Refusals of a field-dependent medium on an engine (build backstops of definition_nonlinear3d)."""
    if engine.precision != 'single':
        raise ValueError(f'em_fdtd_3d: a {what} needs single precision fields, the engine stores {engine.precision}')
    if engine.fields.imag is not None:
        raise ValueError(f'em_fdtd_3d: a {what} is not available with a Bloch wave vector k != 0: its response to the '
                         'real field would mix the +k and -k parts of the complex field')
    if engine.polar:
        raise NotImplementedError(f'em_fdtd_3d: a {what} is not available on a cylindrical (r, phi, z) sector yet: '
                                  'its cell sums use Cartesian face shares')
    if engine.design_index is not None:
        raise ValueError(f'em_fdtd_3d: a {what} cannot be combined with a design region: the adjoint gradient knows '
                         'linear media only')
    if engine.n_step:
        raise RuntimeError(f'em_fdtd_3d: add a {what} before the first step')
    if tuple(mask.shape) != engine.shape or mask.dtype != np.bool_:
        raise ValueError(f'em_fdtd_3d: a {what} needs a bool mask of the grid shape {engine.shape}, got {mask.dtype} '
                         f'{tuple(mask.shape)}')


def check_crystal(engine, window, mask, what):
    """ValueError when a medium lies in or touches cells with off-diagonal permittivity (after the index build)."""
    if engine.tensor_update is not None and engine.tensor_update.touches(engine, window, mask):
        raise ValueError(f'em_fdtd_3d: a {what} lies in or touches cells with off-diagonal permittivity (eps_xy, '
                         'eps_xz, eps_yz), whose coupled E update knows linear lossless media only: keep one cell of '
                         'a material with a diagonal permittivity between them')


class NonlinearMedia3D:
    """All nonlinear media of one FDTDEngine3D on the one box around them (header): p = P / eps0 on the faces, the cell
    arrays chi3 and index change; with absorption E^n, c_tpa and the conductivity; with carriers their density
    (float64) and four coefficients. Allocated by the first refresh (engine.rebuild_materials), rewritten in place."""

    def __init__(self, engine):
        self.regions = []              # [(window, cropped mask, nonlinear_cell_coefficients)]; later ones win
        self.dispersive_regions = ()   # EMPhysics3D's live list [(pole, window, mask)] (chi at the pump joins n0^2)
        self.pole_term = 0.0           # largest leap-frog pole term of the model (physics3d._refresh_materials)
        self.lossy = self.carriers = False
        self.box = None
        self._xp = engine.xp
        self._checked_step = 0
        self._lowest_change = -math.inf   # index change below which a step may be unstable (refresh)
        self._smallest_eps = 1.0

    def add(self, engine, mask, **parameters):
        """One medium on a full-grid bool cell mask; parameters: nonlinear_cell_coefficients (SI)."""
        check_medium(engine, mask, 'nonlinear medium')
        if parameters.get('d_eff'):
            raise ValueError('em_fdtd_3d: a nonlinear medium has no second-order response (d_eff): in 3D it needs the '
                             'crystal tensor; use chi2_medium of em_fdfd_3d')
        coefficients = nonlinear_cell_coefficients(engine.dt, **parameters)
        region = crop_mask(mask, self._xp)
        if region is None:
            return
        self.regions.append((*region, coefficients))
        self.lossy = self.lossy or coefficients['tpa'] != 0.0
        self.carriers = self.carriers or (coefficients['carriers'] and coefficients['tpa'] != 0.0)
        self.box = None   # allocated by the next refresh

    @property
    def window(self):
        """Grid slices of the union bounding box of the media."""
        return tuple(slice(min(window[axis].start for window, _, _ in self.regions),
                           max(window[axis].stop for window, _, _ in self.regions)) for axis in range(3))

    @property
    def lowers_index(self) -> bool:
        """Whether a medium can lower the permittivity (n2 < 0, free-carrier index change)."""
        return any(coefficients['kerr'] < 0.0 or (coefficients['fcd'] < 0.0 and coefficients['tpa'] != 0.0)
                   for _, _, coefficients in self.regions)

    # ---- build ----
    def _allocate(self, engine):
        xp, window = self._xp, self.window
        self.box = tuple(slice(0, count) if periodic and cells.start == 0
                         else slice(max(cells.start - 1, 0), cells.stop)
                         for cells, count, periodic in zip(window, engine.shape, engine.periodic))
        origin = tuple(cells.start for cells in self.box)
        self.shape = tuple(cells.stop - cells.start for cells in self.box)
        self._launch = launch(self.shape)
        self._box_ints = (*(np.int32(value) for value in (*origin, *self.shape)), *engine._ints,
                          *engine._periodic_ints)
        self._mirror_rows = mirror_cell_rows(engine, self.box)
        none32, none64 = xp.zeros((1, 1, 1), dtype=DTYPE), xp.zeros((1, 1, 1), dtype=np.float64)

        def cells(present=True):
            return xp.zeros(self.shape, dtype=DTYPE) if present else none32
        self.polarization = [cells() for _ in range(3)]            # P / eps0 [V/m] on the box faces
        self.previous = [cells(self.lossy) for _ in range(3)]      # E^n
        self.index, self.conductivity = cells(), cells(self.lossy)
        self.chi3, self.tpa = cells(), cells(self.lossy)
        self.fca, self.fcd, self.dt_tau, self.pair = (cells(self.carriers) for _ in range(4))
        self.density = xp.zeros(self.shape, dtype=np.float64) if self.carriers else none64   # [1/m^3]

    def refresh(self, engine):
        """Cell coefficients from the current material index: n0^2 = the mean of the cell's eps_xx, eps_yy, eps_zz +
        Re chi of the poles on it at the medium's pump wavelength; conductors take no response. The state stays."""
        if self.box is None:
            self._allocate(engine)
        xp, origin = self._xp, tuple(cells.start for cells in self.box)
        arrays = {'kerr': self.chi3, 'tpa': self.tpa} if self.lossy else {'kerr': self.chi3}
        if self.carriers:
            arrays.update(fca=self.fca, fcd=self.fcd, dt_tau=self.dt_tau, pair=self.pair)
        for array in arrays.values():
            array.fill(0)
        table = (engine.table_eps_x + engine.table_eps_y + engine.table_eps_z) * DTYPE(1.0 / 3.0)
        lowest = xp.minimum(xp.minimum(engine.table_eps_x, engine.table_eps_y), engine.table_eps_z)
        requirement = (C0 * engine.dt) ** 2 * sum(1.0 / width ** 2 for width in engine._finest_widths)
        self._lowest_change, self._smallest_eps = -math.inf, math.inf
        for window, mask, coefficients in self.regions:
            check_crystal(engine, window, mask, 'nonlinear medium')
            ids = engine.material_id[window]
            squared = table[ids]
            medium = mask & (squared > 0)   # a conductor inside the selection: no response
            for pole, pole_window, pole_mask in self.dispersive_regions:
                overlap = tuple(slice(max(mine.start, cells.start), min(mine.stop, cells.stop))
                                for mine, cells in zip(window, pole_window))
                if any(part.stop <= part.start for part in overlap):
                    continue
                plain, share = (pole.pole, 1.0 / 3.0) if isinstance(pole, AxisPole) else (pole, 1.0)   # of the mean
                change = DTYPE(share * complex(plain.susceptibility(coefficients['omega_pump'])).real)
                squared[tuple(slice(part.start - mine.start, part.stop - mine.start)
                              for part, mine in zip(overlap, window))] += change * pole_mask[
                    tuple(slice(part.start - cells.start, part.stop - cells.start)
                          for part, cells in zip(overlap, pole_window))]
            smallest = float(xp.where(medium, squared, np.inf).min())
            if not smallest > 0.0:
                raise ValueError('em_fdtd_3d: a nonlinear medium has a squared index n0^2 = '
                                 f'{smallest:.4g} <= 0 at its pump wavelength ({_pump(coefficients):.4g} m, poles '
                                 'included): n2, beta and the free-carrier values describe a transparent material; '
                                 'select the dielectric only or correct pump_wavelength')
            self._smallest_eps = min(self._smallest_eps, smallest)
            if coefficients['kerr'] < 0.0 or coefficients['fcd'] < 0.0:
                margin = float(xp.where(medium, lowest[ids] - requirement / engine.table_mu[ids], np.inf).min())
                self._lowest_change = max(self._lowest_change, -(margin - self.pole_term) / 3.0)
            local = tuple(slice(cells.start - start, cells.stop - start) for cells, start in zip(window, origin))
            scales = {'kerr': squared, 'tpa': squared}
            if self.carriers:
                scales['fca'] = scales['fcd'] = xp.sqrt(xp.maximum(squared, DTYPE(0.0)))
            for name, array in arrays.items():
                value = DTYPE(coefficients[name])
                view = array[local]
                view[mask] = 0   # a later medium replaces an earlier one, also in what it leaves out
                xp.copyto(view, value * scales[name] if name in scales else xp.full_like(view, value), where=medium)

    # ---- stepping (engine3d.advance) ----
    def begin(self, engine):
        """Before the E update: keep E^n, advance the carrier density by the generation at E^n (implicit Euler)."""
        if not self.lossy:
            return
        fields, (grid, block) = engine.fields, self._launch
        nonlinear_begin_3d(grid, block, (*self.previous, self.density, fields.ex, fields.ey, fields.ez, self.tpa,
                                         self.pair, self.dt_tau, *self._box_ints, np.float64(engine.dt),
                                         np.int32(self.carriers)))

    def solve(self, engine, accumulate):
        """After every other E increment of the step and the mirror rows: E^{n+1} and p^{n+1} (header), the absorbed
        energy into q_accum; the caller writes the mirror rows again."""
        materials = (engine.material_id, engine.table_eps_x, engine.table_eps_y, engine.table_eps_z,
                     engine.table_sigma)
        face_args = engine._face_args()
        if self._mirror_rows:   # row copies between the launches: no graph
            self._solve_block(engine, materials, face_args, accumulate)
        else:
            q_part = (id(engine.q_accum), engine.q_box) if accumulate else None
            engine._fixed_block(('nonlinear', *map(id, materials), id(face_args[0]), id(face_args[1]),
                                 int(face_args[2]), q_part),
                                (materials, face_args, engine.q_accum if accumulate else None),
                                lambda: self._solve_block(engine, materials, face_args, accumulate))
        if engine.n_step + 1 - self._checked_step >= CHECK_STEPS:
            self._checked_step = engine.n_step + 1
            self.check(engine)

    def _solve_block(self, engine, materials, face_args, accumulate):
        fields, (grid, block) = engine.fields, self._launch
        e_fields = (fields.ex, fields.ey, fields.ez)
        lossy, eps0_inv_dt = np.int32(self.lossy), DTYPE(EPS0 / engine.dt)
        geometry = (*materials, *face_args, *engine.shares[0], *engine.shares[1], *engine.shares[2], *self._box_ints,
                    engine._dt32, eps0_inv_dt)
        nonlinear_rhs_3d(grid, block, (*self.polarization, *e_fields, *geometry))
        for sweep in range(SWEEPS):
            self._cells(engine)
            nonlinear_faces_3d(grid, block, (*e_fields, *self.polarization, *self.previous, self.index,
                                             self.conductivity, self.chi3, *geometry, lossy,
                                             np.int32(sweep == SWEEPS - 1)))
        if accumulate and self.lossy:   # the conductivity of the last solve with the final field: its exact work
            q_origin, q_shape = engine.q_box
            nonlinear_loss_3d(grid, block, (engine.q_accum, *e_fields, *self.previous, self.conductivity,
                                            *self._box_ints, *(np.int32(value) for value in (*q_origin, *q_shape)),
                                            engine._dt32))

    def _cells(self, engine):
        """Index change and conductivity of the cells from the present E (and E^n)."""
        fields, (grid, block) = engine.fields, self._launch
        nonlinear_cells_3d(grid, block, (self.index, self.conductivity, fields.ex, fields.ey, fields.ez,
                                         *self.previous, self.chi3, self.tpa, self.fca, self.fcd, self.density,
                                         *self._box_ints, np.int32(self.lossy), np.int32(self.carriers)))
        for ghost, inner in self._mirror_rows:
            self.index[ghost] = self.index[inner]
            if self.lossy:
                self.conductivity[ghost] = self.conductivity[inner]

    def check(self, engine):
        """RuntimeError for a non-finite field or an index drop beyond the stable time step, the overridable refusal of
        a response too strong for a third-order model (header; host sync)."""
        low, high = float(self.index.min()), float(self.index.max())
        if not (math.isfinite(low) and math.isfinite(high)):
            raise RuntimeError(f'em_fdtd_3d: the field in a nonlinear medium is no longer finite at step '
                               f'{engine.n_step + 1}: lower the source amplitude or courant_factor')
        if low < self._lowest_change:
            raise RuntimeError(f'em_fdtd_3d: a nonlinear medium lowers its permittivity by {-low:.3g}, more than the '
                               f'{-self._lowest_change:.3g} the time step allows (a lower index means faster light): '
                               'lower courant_factor or the source amplitude')
        strength = max(high, -low) / self._smallest_eps
        if strength > STRENGTH_LIMIT:
            model_check_of(engine.domain).refuse(
                f'em_fdtd_3d: the nonlinear permittivity change reaches {strength:.2g} of the linear one (limit '
                f'{STRENGTH_LIMIT:g}): a third-order response is the first term of a series that no longer converges '
                'there; lower the source amplitude',
                'the index keeps growing with the intensity without saturation, and the local solve leaves an error '
                f'of about strength^{SWEEPS + 1} x omega dt per step', key='nonlinear strength')

    # ---- state ----
    def polarize(self, engine):
        """p of the present E, for a run that starts from a field instead of from zero."""
        self._cells(engine)
        for axis, name in enumerate(('ex', 'ey', 'ez')):
            field = getattr(engine.fields, name)[self.box]
            shares = [share[self.box[axis]].reshape(_row_shape(axis)) for share in engine.shares[axis]]
            whole = self.shape[axis] == engine.shape[axis]
            partner = upper_values(self.index, axis, engine.periodic[axis] and whole,
                                   self.box[axis].stop == engine.shape[axis] and not engine.periodic[axis])
            self.polarization[axis][...] = (shares[0] * self.index + shares[1] * partner) * field

    def reset(self):
        """The state of a run that has not started (port_sweep3d.reset_engine)."""
        for array in (*self.polarization, *self.previous, self.index, self.conductivity, self.density):
            array.fill(0)
        self._checked_step = 0

    def loss_box(self):
        """(origin, shape) of the cells that absorb (engine3d._loss_boxes); None without two-photon absorption."""
        if not self.lossy or not self.regions:
            return None
        window = self.window
        return tuple(cells.start for cells in window), tuple(cells.stop - cells.start for cells in window)


def _pump(coefficients) -> float:
    return 2.0 * math.pi * C0 / coefficients['omega_pump']
