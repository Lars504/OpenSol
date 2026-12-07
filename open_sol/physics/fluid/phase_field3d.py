"""Conservative Allen-Cahn phase field of FluidPhysics3D (fluid_flow_3d multiphase), lattice units (dx = dt = 1), as
three fused kernels per lattice step (core.kernels raw twins: RawKernel + numpy twin):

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
import numpy as np

from ...core.backend import cp
from ...core.kernels import raw_twin
from .lattice import FACE_PERIODIC, FACE_SLIP, FACE_WALL
from .lattice3d import DIRECTIONS_3D, N_DIRECTIONS_3D, WEIGHTS_3D

MAX_MOBILITY = 1.0 / 6.0       # explicit diffusion limit of the 3D face-flux update (lattice units)
MIN_INTERFACE_WIDTH = 2.0      # cells: thinner tanh profiles are not resolved by the D3Q19 stencils
PHASE_FIELD_LAUNCHES = 3       # kernel launches per lattice step besides the flow step (time estimate)
N_PHASE_DERIVATIVES = 4        # d/dx, d/dy, d/dz, Laplacian
_NORM_FLOOR = 1e-12            # |grad phi| below which the sharpening normal is 0
_LINKS = tuple((tuple(int(value) for value in DIRECTIONS_3D[q]), float(WEIGHTS_3D[q]))
               for q in range(1, N_DIRECTIONS_3D))

_PHASE_SOURCE = r'''
__device__ __forceinline__ float wetting_value(const float phi, const float wetting)
{
    const float c = fminf(fmaxf(phi, 0.f), 1.f);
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
    const float w[19] = {1.f / 3.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, \
                         1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, \
                         1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f};

extern "C" __global__
void phase_extend(const float* __restrict__ phase, const bool* __restrict__ fluid, const int* __restrict__ face_kind,
                  const float wetting, const int wx, const int wy, const int wz, float* __restrict__ extended)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    if (n >= wx * wy * wz) return;
    if (fluid[n]) { extended[n] = phase[n]; return; }
    PHASE_TABLES
    const int k = n % wz, j = (n / wz) % wy, i = n / (wy * wz);
    const int size[3] = {wx, wy, wz};
    const bool periodic[3] = {face_kind[0] == 4, face_kind[2] == 4, face_kind[4] == 4};
    float total = 0.f, weight = 0.f;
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
void phase_derivatives(const float* __restrict__ extended, const bool* __restrict__ fluid,
                       const int* __restrict__ face_kind, const float wetting, const int wx, const int wy,
                       const int wz, float* __restrict__ derivatives)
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
    const float centre = extended[n];
    float gx = 0.f, gy = 0.f, gz = 0.f, lap = 0.f;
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
        float value = extended[(t[0] * wy + t[1]) * wz + t[2]];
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

__device__ __forceinline__ float sharpened(const float* __restrict__ phase, const float* __restrict__ derivatives,
                                           const int c, const int axis, const int n_cells, const float sharpen)
{
    const float gx = derivatives[c], gy = derivatives[n_cells + c], gz = derivatives[2 * n_cells + c];
    float norm = sqrtf(gx * gx + gy * gy + gz * gz);
    norm = norm > 1e-12f ? norm : 1.f;
    const float p = fminf(fmaxf(phase[c], 0.f), 1.f);
    return p * (1.f - p) * sharpen / norm * derivatives[axis * n_cells + c];
}

__device__ __forceinline__ float face_flux(const float* __restrict__ phase, const float* __restrict__ velocity,
                                           const float* __restrict__ derivatives, const int lo, const int hi,
                                           const int axis, const int n_cells, const float mobility,
                                           const float sharpen)
{
    const float phi_lo = phase[lo], phi_hi = phase[hi];
    const float u = 0.5f * (velocity[axis * n_cells + lo] + velocity[axis * n_cells + hi]);
    const float psi = 0.5f * (sharpened(phase, derivatives, lo, axis, n_cells, sharpen)
                              + sharpened(phase, derivatives, hi, axis, n_cells, sharpen));
    return 0.5f * (phi_lo + phi_hi) * u + mobility * (psi - (phi_hi - phi_lo));
}

extern "C" __global__
void phase_advance(const float* __restrict__ phase, const float* __restrict__ velocity,
                   const float* __restrict__ derivatives, const bool* __restrict__ fluid,
                   const int* __restrict__ face_kind, const float mobility, const float sharpen, const int wx,
                   const int wy, const int wz, float* __restrict__ phase_out)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    const int n_cells = wx * wy * wz;
    if (n >= n_cells) return;
    if (!fluid[n]) { phase_out[n] = 0.f; return; }
    const int k = n % wz, j = (n / wz) % wy, i = n / (wy * wz);
    const int index[3] = {i, j, k};
    const int size[3] = {wx, wy, wz};
    const int stride[3] = {wy * wz, wz, 1};
    float outflow = 0.f;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int side = 0; side < 2; ++side) {
            const int step = side ? 1 : -1;
            int t = index[a] + step;
            float flux;   // along +axis through the face on this side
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


# ---- numpy twins (the kernels' arithmetic, vectorised) ----
def _wetting_host(phi, wetting):
    clipped = np.clip(phi, np.float32(0.0), np.float32(1.0))
    return phi + np.float32(wetting) * clipped * (np.float32(1.0) - clipped)


_NEIGHBOURS = {}   # (shape, kinds, offset) -> _neighbour_host result (the twins' index maps, built once)


def _neighbour_host(shape, kinds, offset):
    """(flat index of the target cell (periodic wrapped, else clamped), inside (no clamp), crossed wall) per window
    cell for the link offset (cached per window shape and face kinds)."""
    key = (tuple(shape), tuple(kinds), tuple(offset))
    if key not in _NEIGHBOURS:
        if len(_NEIGHBOURS) > 256:
            _NEIGHBOURS.clear()
        _NEIGHBOURS[key] = _build_neighbour_host(shape, kinds, offset)
    return _NEIGHBOURS[key]


def _build_neighbour_host(shape, kinds, offset):
    grids = np.indices(shape)
    targets, inside, wall = [], np.ones(shape, dtype=bool), np.zeros(shape, dtype=bool)
    for a in range(3):
        t = grids[a] + offset[a]
        out = (t < 0) | (t >= shape[a])
        if kinds[2 * a] == FACE_PERIODIC:
            t = np.mod(t, shape[a])
        else:
            inside &= ~out
            wall |= ((t < 0) & (kinds[2 * a] == FACE_WALL)) | ((t >= shape[a]) & (kinds[2 * a + 1] == FACE_WALL))
            t = np.clip(t, 0, shape[a] - 1)
        targets.append(t)
    return np.ravel_multi_index(targets, shape), inside, wall


def _phase_extend_host(phase, fluid, face_kind, wetting, wx, wy, wz, extended):
    shape = (int(wx), int(wy), int(wz))
    kinds = [int(value) for value in face_kind]
    flat_phase, flat_fluid = phase.reshape(-1), fluid.reshape(-1)
    total = np.zeros(shape, dtype=np.float32)
    weight = np.zeros(shape, dtype=np.float32)
    for offset, link_weight in _LINKS:
        target, inside, _ = _neighbour_host(shape, kinds, offset)
        counted = inside & flat_fluid[target]
        total += np.where(counted, np.float32(link_weight) * _wetting_host(flat_phase[target], wetting),
                          np.float32(0.0))
        weight += np.where(counted, np.float32(link_weight), np.float32(0.0))
    solid = np.where(weight > 0.0, total / np.where(weight > 0.0, weight, np.float32(1.0)), np.float32(0.0))
    fluid_cells = fluid.reshape(shape)
    extended.reshape(shape)[...] = np.where(fluid_cells, phase.reshape(shape), solid)


def _phase_derivatives_host(extended, fluid, face_kind, wetting, wx, wy, wz, derivatives):
    shape = (int(wx), int(wy), int(wz))
    kinds = [int(value) for value in face_kind]
    flat = extended.reshape(-1)
    centre = extended.reshape(shape)
    gradient = [np.zeros(shape, dtype=np.float32) for _ in range(3)]
    laplacian = np.zeros(shape, dtype=np.float32)
    for offset, link_weight in _LINKS:
        target, _, wall = _neighbour_host(shape, kinds, offset)
        value = flat[target]
        value = np.where(wall, _wetting_host(value, wetting), value)
        for a in range(3):
            if offset[a]:
                gradient[a] += np.float32(3.0 * link_weight * offset[a]) * value
        laplacian += np.float32(6.0 * link_weight) * (value - centre)
    out = derivatives.reshape((4,) + shape)
    fluid_cells = fluid.reshape(shape)
    for index, values in enumerate((*gradient, laplacian)):
        out[index] = np.where(fluid_cells, values, np.float32(0.0))


def _sharpened_host(phase, derivatives, axis, sharpen):
    gx, gy, gz = derivatives[0], derivatives[1], derivatives[2]
    norm = np.sqrt(gx * gx + gy * gy + gz * gz)
    norm = np.where(norm > np.float32(_NORM_FLOOR), norm, np.float32(1.0))
    clipped = np.clip(phase, np.float32(0.0), np.float32(1.0))
    return clipped * (np.float32(1.0) - clipped) * np.float32(sharpen) / norm * derivatives[axis]


def _phase_advance_host(phase, velocity, derivatives, fluid, face_kind, mobility, sharpen, wx, wy, wz, phase_out):
    shape = (int(wx), int(wy), int(wz))
    kinds = [int(value) for value in face_kind]
    phi = phase.reshape(shape)
    vel = velocity.reshape((3,) + shape)
    der = derivatives.reshape((4,) + shape)
    fluid_cells = fluid.reshape(shape)
    mobility, half = np.float32(mobility), np.float32(0.5)
    outflow = np.zeros(shape, dtype=np.float32)
    for a in range(3):
        psi = _sharpened_host(phi, der, a, sharpen)
        for side in (0, 1):
            offset = [0, 0, 0]
            offset[a] = 1 if side else -1
            target, inside, _ = _neighbour_host(shape, kinds, offset)
            boundary = ~inside
            neighbour_fluid = inside & fluid_cells.reshape(-1)[target]
            phi_s, u_s, psi_s = phi.reshape(-1)[target], vel[a].reshape(-1)[target], psi.reshape(-1)[target]
            lo_phi, hi_phi = (phi, phi_s) if side else (phi_s, phi)
            lo_u, hi_u = (vel[a], u_s) if side else (u_s, vel[a])
            lo_psi, hi_psi = (psi, psi_s) if side else (psi_s, psi)
            flux = (half * (lo_phi + hi_phi) * (half * (lo_u + hi_u))
                    + mobility * (half * (lo_psi + hi_psi) - (hi_phi - lo_phi)))
            closed = kinds[2 * a + side] in (FACE_WALL, FACE_SLIP)
            edge = np.float32(0.0) if closed else phi * vel[a]
            flux = np.where(boundary, edge, np.where(neighbour_fluid, flux, np.float32(0.0)))
            outflow += flux if side else -flux
    phase_out.reshape(shape)[...] = np.where(fluid_cells, phi - outflow, np.float32(0.0))


phase_extend = raw_twin('fluid.phase_extend', cp.RawKernel(_PHASE_SOURCE, 'phase_extend'), _phase_extend_host)
phase_derivatives = raw_twin('fluid.phase_derivatives', cp.RawKernel(_PHASE_SOURCE, 'phase_derivatives'),
                             _phase_derivatives_host)
phase_advance = raw_twin('fluid.phase_advance', cp.RawKernel(_PHASE_SOURCE, 'phase_advance'), _phase_advance_host)
