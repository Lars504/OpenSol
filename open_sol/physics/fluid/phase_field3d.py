"""Conservative Allen-Cahn phase field of FluidPhysics3D (fluid_flow_3d multiphase), lattice units (dx = dt = 1), as
three fused kernels per lattice step (core.kernels real raw twins: a RawKernel per real type + numpy twin):

    d phi / dt + div(phi u) = div(M (grad phi - (4 / W) phi (1 - phi) n)),   n = grad phi / |grad phi|,

phi = 1 in the first fluid (the material), 0 in the second; equilibrium profile phi = (1 + tanh(2 xi / W)) / 2.

1. phase_extend: solid cells get the D3Q19-weighted mean of the wetting values wetting(phi) = phi + cos(theta) 4 / W
   clip(phi) (1 - clip(phi)) of their in-window (periodic-wrapped) fluid neighbours (0 without one); fluid cells copy
   phi.
2. phase_derivatives: isotropic D3Q19 gradient (3 sum w c phi(x + c)) and Laplacian (6 sum w (phi(x + c) - phi(x)))
   of the extended phase on the fluid cells. A link leaving the window through a non-periodic face reads the cell
   clamped back into the window; if any face it crosses is a wall, that value is replaced by its wetting value
   (slip / inlet / pressure faces: zero gradient). theta is the contact angle through phase 1.
3. phase_advance: one explicit face-flux step into a second buffer: between two fluid cells (and across periodic
   faces) the face flux F = (phi_L + phi_H) / 2 (u_L + u_H) / 2 + M ((psi_L + psi_H) / 2 - (phi_H - phi_L)), psi =
   (4 / W) phi (1 - phi) n along the axis, evaluated in the same order from both sides (sum(phi) is conserved to
   rounding); no flux through wall / slip faces or solid faces; inlet / pressure faces carry the advective flux
   phi u of the edge cell only.

The surface tension (mu grad phi, mu = 4 beta phi (phi - 1)(phi - 1/2) - kappa lap phi, beta = 12 sigma / W, kappa = 3
sigma W / 2), the density, viscosity and pressure / viscous force corrections of a density ratio enter inside the
lattice step (lattice3d MULTIPHASE)."""
from typing import NamedTuple

import numpy as np

from ...core.kernels import real_raw_twin
from .lattice import FACE_PERIODIC, FACE_SLIP, FACE_WALL
from .lattice3d import (DIRECTIONS_3D, HOST_CELL_BLOCK, N_DIRECTIONS_3D, WEIGHTS_3D, host_index_dtype,
                        kept_host_map)

MAX_MOBILITY = 1.0 / 6.0       # explicit diffusion limit of the 3D face-flux update (lattice units)
PHASE_FIELD_LAUNCHES = 3       # kernel launches per lattice step besides the flow step (time estimate)
N_PHASE_DERIVATIVES = 4        # d/dx, d/dy, d/dz, Laplacian
_NORM_FLOOR = 1e-12            # |grad phi| below which the sharpening normal is 0
_LINKS = tuple((tuple(int(value) for value in DIRECTIONS_3D[q]), float(WEIGHTS_3D[q]))
               for q in range(1, N_DIRECTIONS_3D))

_PHASE_SOURCE = r'''
__device__ __forceinline__ real_t wetting_value(const real_t phi, const real_t wetting)
{
    const real_t c = fminf(fmaxf(phi, 0.f), 1.f);
    return phi + wetting * c * (1.f - c);
}

__device__ __forceinline__ int wrap_axis(const int index, const int size)
{
    return index < 0 ? index + size : (index >= size ? index - size : index);
}

#define PHASE_TABLES \
    const int cx[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0}; \
    const int cy[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1}; \
    const int cz[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1}; \
    const real_t w[19] = {1.f / 3.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, \
                         1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, \
                         1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f};

extern "C" __global__
void phase_extend(const real_t* __restrict__ phase, const bool* __restrict__ fluid, const int* __restrict__ face_kind,
                  const real_t wetting, const int wx, const int wy, const int wz, real_t* __restrict__ extended)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    if (n >= wx * wy * wz) return;
    if (fluid[n]) { extended[n] = phase[n]; return; }
    PHASE_TABLES
    const int k = n % wz, j = (n / wz) % wy, i = n / (wy * wz);
    const int size[3] = {wx, wy, wz};
    const bool periodic[3] = {face_kind[0] == 4, face_kind[2] == 4, face_kind[4] == 4};
    real_t total = 0.f, weight = 0.f;
#pragma unroll
    for (int q = 1; q < 19; ++q) {
        int t[3] = {i + cx[q], j + cy[q], k + cz[q]};
        bool inside = true;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            if (t[a] < 0 || t[a] >= size[a]) {
                if (periodic[a]) t[a] = wrap_axis(t[a], size[a]); else inside = false;
            }
        }
        if (!inside) continue;
        const int s = (t[0] * wy + t[1]) * wz + t[2];
        if (!fluid[s]) continue;
        total += w[q] * wetting_value(phase[s], wetting);
        weight += w[q];
    }
    extended[n] = weight > 0.f ? total / weight : 0.f;
}

extern "C" __global__
void phase_derivatives(const real_t* __restrict__ extended, const bool* __restrict__ fluid,
                       const int* __restrict__ face_kind, const real_t wetting, const int wx, const int wy,
                       const int wz, real_t* __restrict__ derivatives)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    const int n_cells = wx * wy * wz;
    if (n >= n_cells) return;
    if (!fluid[n]) {
        derivatives[n] = 0.f; derivatives[n_cells + n] = 0.f; derivatives[2 * n_cells + n] = 0.f;
        derivatives[3 * n_cells + n] = 0.f;
        return;
    }
    PHASE_TABLES
    const int k = n % wz, j = (n / wz) % wy, i = n / (wy * wz);
    const int size[3] = {wx, wy, wz};
    const bool periodic[3] = {face_kind[0] == 4, face_kind[2] == 4, face_kind[4] == 4};
    const real_t centre = extended[n];
    real_t gx = 0.f, gy = 0.f, gz = 0.f, lap = 0.f;
#pragma unroll
    for (int q = 1; q < 19; ++q) {
        int t[3] = {i + cx[q], j + cy[q], k + cz[q]};
        bool wall = false;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            if (t[a] < 0 || t[a] >= size[a]) {
                if (periodic[a]) {
                    t[a] = wrap_axis(t[a], size[a]);
                } else {
                    wall = wall || face_kind[2 * a + (t[a] >= size[a] ? 1 : 0)] == 0;
                    t[a] = t[a] < 0 ? 0 : size[a] - 1;
                }
            }
        }
        real_t value = extended[(t[0] * wy + t[1]) * wz + t[2]];
        if (wall) value = wetting_value(value, wetting);
        gx += 3.f * w[q] * cx[q] * value;
        gy += 3.f * w[q] * cy[q] * value;
        gz += 3.f * w[q] * cz[q] * value;
        lap += 6.f * w[q] * (value - centre);
    }
    derivatives[n] = gx;
    derivatives[n_cells + n] = gy;
    derivatives[2 * n_cells + n] = gz;
    derivatives[3 * n_cells + n] = lap;
}

__device__ __forceinline__ real_t sharpened(const real_t* __restrict__ phase, const real_t* __restrict__ derivatives,
                                           const int c, const int axis, const int n_cells, const real_t sharpen)
{
    const real_t gx = derivatives[c], gy = derivatives[n_cells + c], gz = derivatives[2 * n_cells + c];
    real_t norm = sqrtf(gx * gx + gy * gy + gz * gz);
    norm = norm > 1e-12f ? norm : 1.f;
    const real_t p = fminf(fmaxf(phase[c], 0.f), 1.f);
    return p * (1.f - p) * sharpen / norm * derivatives[axis * n_cells + c];
}

__device__ __forceinline__ real_t face_flux(const real_t* __restrict__ phase, const real_t* __restrict__ velocity,
                                           const real_t* __restrict__ derivatives, const int lo, const int hi,
                                           const int axis, const int n_cells, const real_t mobility,
                                           const real_t sharpen)
{
    const real_t phi_lo = phase[lo], phi_hi = phase[hi];
    const real_t u = 0.5f * (velocity[axis * n_cells + lo] + velocity[axis * n_cells + hi]);
    const real_t psi = 0.5f * (sharpened(phase, derivatives, lo, axis, n_cells, sharpen)
                              + sharpened(phase, derivatives, hi, axis, n_cells, sharpen));
    return 0.5f * (phi_lo + phi_hi) * u + mobility * (psi - (phi_hi - phi_lo));
}

extern "C" __global__
void phase_advance(const real_t* __restrict__ phase, const real_t* __restrict__ velocity,
                   const real_t* __restrict__ derivatives, const bool* __restrict__ fluid,
                   const int* __restrict__ face_kind, const real_t mobility, const real_t sharpen, const int wx,
                   const int wy, const int wz, real_t* __restrict__ phase_out)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    const int n_cells = wx * wy * wz;
    if (n >= n_cells) return;
    if (!fluid[n]) { phase_out[n] = 0.f; return; }
    const int k = n % wz, j = (n / wz) % wy, i = n / (wy * wz);
    const int index[3] = {i, j, k};
    const int size[3] = {wx, wy, wz};
    const int stride[3] = {wy * wz, wz, 1};
    real_t outflow = 0.f;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int side = 0; side < 2; ++side) {
            const int step = side ? 1 : -1;
            int t = index[a] + step;
            real_t flux;   // along +axis through the face on this side
            if (t < 0 || t >= size[a]) {
                if (face_kind[2 * a] == 4) {
                    t = t < 0 ? t + size[a] : t - size[a];
                } else {
                    const int kind = face_kind[2 * a + side];
                    flux = (kind == 0 || kind == 1) ? 0.f : phase[n] * velocity[a * n_cells + n];
                    outflow += side ? flux : -flux;
                    continue;
                }
            }
            const int s = n + (t - index[a]) * stride[a];
            if (!fluid[s]) continue;
            flux = side ? face_flux(phase, velocity, derivatives, n, s, a, n_cells, mobility, sharpen)
                        : face_flux(phase, velocity, derivatives, s, n, a, n_cells, mobility, sharpen);
            outflow += side ? flux : -flux;
        }
    }
    phase_out[n] = phase[n] - outflow;
}
'''


# ---- numpy twins (the kernels' arithmetic, the 18 links / 3 axes of a step batched through one index map) ----
_LINK_OFFSETS = np.array([offset for offset, _ in _LINKS])    # (18, 3); links 0 .. 5: +x, -x, +y, -y, +z, -z
_REAL_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))
_LINK_WEIGHTS = {real: np.array([weight for _, weight in _LINKS], dtype=real) for real in _REAL_DTYPES}
_DERIVATIVE_ROWS = {real: np.array([*(3.0 * WEIGHTS_3D[1:] * _LINK_OFFSETS.T), 6.0 * WEIGHTS_3D[1:]], dtype=real)
                    for real in _REAL_DTYPES}                                     # (4, 18): d/dx, d/dy, d/dz, Laplacian
_ZERO, _HALF, _ONE = np.float32(0.0), np.float32(0.5), np.float32(1.0)


class _EdgeFaces(NamedTuple):
    """Faces (E) of the window boundary on one side (low / high) of their cells."""
    position: np.ndarray    # (E,) flat index into the (3, n) face fluxes
    cell: np.ndarray        # (E,) window cell
    is_open: np.ndarray     # (E,) float32: 1 inlet / pressure face (advective flux), 0 wall / slip


class _PhaseMap(NamedTuple):
    """Neighbour maps of one window shape and set of face kinds."""
    index: np.ndarray             # (18, n) cell n + c_q, periodic wrapped, else clamped into the window
    inside: np.ndarray            # (18, n) bool: not clamped
    wall_links: tuple             # per block of HOST_CELL_BLOCK cells: flat (link, cell of the block) crossing a wall
    high: np.ndarray              # (3, n) the cell one step up each axis (rows of index)
    high_component: np.ndarray    # (3, n) the same as flat index into (3, n) arrays
    low_component: np.ndarray     # (3, n) the cell one step down, as flat index into (3, n) arrays
    low_edge: _EdgeFaces
    high_edge: _EdgeFaces


_PHASE_MAPS = {}     # kept_host_map store


def _phase_map_host(fluid, face_kind, wx, wy, wz):
    shape = (int(wx), int(wy), int(wz))
    return kept_host_map(_PHASE_MAPS, fluid, (shape, face_kind.tobytes()),
                         lambda: _build_phase_map(shape, face_kind.tolist()))


def _build_phase_map(shape, kinds):
    n_cells = shape[0] * shape[1] * shape[2]
    n_links = len(_LINKS)
    dtype = host_index_dtype(n_links * n_cells)
    position = np.unravel_index(np.arange(n_cells), shape)
    index = np.empty((n_links, n_cells), dtype=dtype)
    inside = np.empty((n_links, n_cells), dtype=bool)
    wall = np.zeros((n_links, n_cells), dtype=bool)
    for q, offset in enumerate(_LINK_OFFSETS.tolist()):
        flat, link_inside = 0, np.ones(n_cells, dtype=bool)
        for a in range(3):
            target = position[a] + offset[a]
            if kinds[2 * a] == FACE_PERIODIC:
                target = target % shape[a]
            below, above = target < 0, target >= shape[a]
            link_inside &= ~(below | above)
            wall[q] |= (below & (kinds[2 * a] == FACE_WALL)) | (above & (kinds[2 * a + 1] == FACE_WALL))
            flat = flat * shape[a] + np.clip(target, 0, shape[a] - 1)
        index[q], inside[q] = flat, link_inside
    component = (np.arange(3) * n_cells)[:, None]

    def edge_faces(side):
        outside = np.flatnonzero(~inside[(0 if side else 1):6:2])
        axis, cell = np.divmod(outside, n_cells)
        is_open = np.array([kinds[2 * a + side] not in (FACE_WALL, FACE_SLIP) for a in range(3)], dtype=np.float32)
        return _EdgeFaces(outside, cell, is_open[axis])
    return _PhaseMap(index, inside,
                     tuple(np.flatnonzero(wall[:, start:start + HOST_CELL_BLOCK])
                           for start in range(0, n_cells, HOST_CELL_BLOCK)),
                     index[0:6:2], (index[0:6:2] + component).astype(dtype), (index[1:6:2] + component).astype(dtype),
                     edge_faces(0), edge_faces(1))


def _wetting_host(phi, wetting):
    clipped = np.minimum(np.maximum(phi, _ZERO), _ONE)
    return phi + phi.dtype.type(wetting) * clipped * (_ONE - clipped)


def _phase_extend_host(phase, fluid, face_kind, wetting, wx, wy, wz, extended):
    phase, extended, fluid_cells = phase.reshape(-1), extended.reshape(-1), fluid.reshape(-1)
    np.copyto(extended, phase)
    solid = np.flatnonzero(~fluid_cells)
    if solid.size == 0:
        return
    maps = _phase_map_host(fluid, face_kind, wx, wy, wz)
    for start in range(0, solid.size, HOST_CELL_BLOCK):
        cells = solid[start:start + HOST_CELL_BLOCK]
        neighbours = maps.index[:, cells]
        counted = maps.inside[:, cells] & fluid_cells[neighbours]
        weights = _LINK_WEIGHTS[phase.dtype][:, None] * counted
        total = np.add.reduce(weights * _wetting_host(phase[neighbours], wetting), axis=0)
        weight = np.add.reduce(weights, axis=0)
        has_fluid = weight > _ZERO
        extended[cells] = np.where(has_fluid, total / np.where(has_fluid, weight, _ONE), _ZERO)


def _phase_derivatives_host(extended, fluid, face_kind, wetting, wx, wy, wz, derivatives):
    maps = _phase_map_host(fluid, face_kind, wx, wy, wz)
    extended, fluid = extended.reshape(-1), fluid.reshape(-1)
    derivatives = derivatives.reshape(4, -1)
    for crossing, start in zip(maps.wall_links, range(0, extended.size, HOST_CELL_BLOCK)):
        cells = slice(start, start + HOST_CELL_BLOCK)
        values = extended.take(maps.index[:, cells])
        if crossing.size:
            flat = values.reshape(-1)
            flat[crossing] = _wetting_host(flat[crossing], wetting)
        values -= extended[cells]     # sum w c = 0: the gradient of the differences is exactly 0 in a uniform phase
        derivatives[:, cells] = np.matmul(_DERIVATIVE_ROWS[values.dtype], values)
    if not fluid.all():
        derivatives[:, ~fluid] = _ZERO


def _set_edge_flux(flux, edge, phase, velocity):
    """Fluxes through the window boundary into flux (3, n): phi u of the edge cell on open faces, else 0."""
    if edge.position.size:
        flux.reshape(-1)[edge.position] = edge.is_open * phase[edge.cell] * velocity.take(edge.position)


def _phase_advance_host(phase, velocity, derivatives, fluid, face_kind, mobility, sharpen, wx, wy, wz, phase_out):
    """The flux through the high face of every cell once; the low face of a cell is the high face of its neighbour."""
    maps = _phase_map_host(fluid, face_kind, wx, wy, wz)
    phase, fluid, phase_out = phase.reshape(-1), fluid.reshape(-1), phase_out.reshape(-1)
    velocity, gradient = velocity.reshape(3, -1), derivatives.reshape(4, -1)[:3]
    norm = np.sqrt(np.add.reduce(gradient * gradient, axis=0))
    norm = np.where(norm > norm.dtype.type(_NORM_FLOOR), norm, _ONE)
    clipped = np.minimum(np.maximum(phase, _ZERO), _ONE)
    sharpened = clipped * (_ONE - clipped) * phase.dtype.type(sharpen) / norm * gradient
    phase_high = phase.take(maps.high)
    advected = phase + phase_high
    advected *= _HALF
    advected *= _HALF * (velocity + velocity.take(maps.high_component))
    flux = sharpened + sharpened.take(maps.high_component)
    flux *= _HALF
    flux -= phase_high - phase
    flux *= phase.dtype.type(mobility)
    flux += advected
    all_fluid = bool(fluid.all())
    if not all_fluid:
        flux *= fluid & fluid.take(maps.high)
    flux_low = flux.take(maps.low_component)
    _set_edge_flux(flux, maps.high_edge, phase, velocity)
    _set_edge_flux(flux_low, maps.low_edge, phase, velocity)
    flux -= flux_low
    np.subtract(phase, np.add.reduce(flux, axis=0), out=phase_out)
    if not all_fluid:
        phase_out[~fluid] = _ZERO


phase_extend = real_raw_twin('fluid.phase_extend', _PHASE_SOURCE, 'phase_extend', _phase_extend_host,
                             float_literals=True)
phase_derivatives = real_raw_twin('fluid.phase_derivatives', _PHASE_SOURCE, 'phase_derivatives',
                                  _phase_derivatives_host, float_literals=True)
phase_advance = real_raw_twin('fluid.phase_advance', _PHASE_SOURCE, 'phase_advance', _phase_advance_host,
                              float_literals=True)
