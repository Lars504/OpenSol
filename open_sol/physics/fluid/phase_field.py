"""Conservative Allen-Cahn phase field of the 2D two-fluid FluidPhysics (laminar_flow multiphase, solver_phase),
lattice units (dx = dt = 1), as three fused kernels per lattice step on the (wx, wy) window (core.kernels real raw
twins: a RawKernel per real type + numpy twin; the D2Q9 counterparts of phase_field3d, same rules):

    d phi / dt + div(phi u) = div(M (grad phi - (4 / W) phi (1 - phi) n)),   n = grad phi / |grad phi|,

phi = 1 in the first fluid (the material), 0 in the second; equilibrium profile phi = (1 + tanh(2 xi / W)) / 2.

1. phase_extend_2d: solid cells get the D2Q9-weighted mean of the wetting values wetting(phi) = phi + cos(theta) 4 / W
   clip(phi) (1 - clip(phi)) of their in-window (periodic-wrapped) fluid neighbours (0 without one); fluid cells copy
   phi.
2. phase_derivatives_2d: isotropic D2Q9 gradient (3 sum w c phi(x + c)) and Laplacian (6 sum w (phi(x + c) - phi(x)))
   of the extended phase on the fluid cells. A link leaving the window through a non-periodic face reads the cell
   clamped back into the window (the exact mirror image across a slip face); if any face it crosses is a wall, that
   value is replaced by its wetting value (slip / inlet / pressure faces: zero gradient). theta is the contact angle
   through phase 1.
3. phase_advance_2d: one explicit face-flux step into a second buffer: between two fluid cells (and across periodic
   faces) the face flux F = (phi_L + phi_H) / 2 (u_L + u_H) / 2 + M ((psi_L + psi_H) / 2 - (phi_H - phi_L)), psi =
   (4 / W) phi (1 - phi) n along the axis, evaluated in the same order from both sides (sum(phi) is conserved to
   rounding); no flux through wall / slip faces or solid faces; inlet / pressure faces carry the advective flux
   phi u of the edge cell only. Explicit limit M <= 1/4 (MAX_MOBILITY).

The surface tension, density, viscosity and the pressure / viscous force corrections of a density ratio enter inside
the lattice step (lattice_phase)."""
import numpy as np

from ...core.kernels import real_raw_twin
from ...core.model_check import ERROR, model_check_of
from .lattice import DIRECTION_X, DIRECTION_Y, FACE_PERIODIC, FACE_SLIP, FACE_WALL, N_DIRECTIONS, WEIGHTS

MAX_MOBILITY = 1.0 / 4.0       # explicit diffusion limit of the 2D face-flux update (lattice units)
# interface width W [cells] of the 2D and 3D phase fields: refused outside MIN .. MAX_INTERFACE_WIDTH (model_check);
# below THINNEST_INTERFACE (one cell: the profile is a step between two cells) no solver takes it
MIN_INTERFACE_WIDTH, MAX_INTERFACE_WIDTH, THINNEST_INTERFACE = 2.0, 10.0, 1.0
INTERFACE_WIDTH_CONSEQUENCE = (
    'an interface thinner than 2 cells is not resolved: it sticks to the grid, and the surface tension and the '
    'spurious currents around it are wrong; one wider than 10 cells smears the phases over the drops, films and walls '
    '(errors ~ (W / R)^2), which lose volume and tension')
PHASE_FIELD_LAUNCHES = 3       # kernel launches per lattice step besides the flow step (time estimate)
N_PHASE_DERIVATIVES = 3        # d/dx, d/dy, Laplacian
_NORM_FLOOR = 1e-12            # |grad phi| below which the sharpening normal is 0 (the kernels' literal)
_LINKS = tuple(((int(DIRECTION_X[q]), int(DIRECTION_Y[q])), float(WEIGHTS[q])) for q in range(1, N_DIRECTIONS))


def check_interface_width(domain, width) -> None:
    """The refusal of an interface width outside the resolved range for solvers built without a model spec (overridden:
    the setting's soft range reports it at validation)."""
    check = model_check_of(domain)
    if check.level == ERROR and not MIN_INTERFACE_WIDTH <= width <= MAX_INTERFACE_WIDTH:
        check.refuse(f"multiphase 'phase_field': interface_width = {width:g} cells should lie in "
                     f'{MIN_INTERFACE_WIDTH:g} .. {MAX_INTERFACE_WIDTH:g}', INTERFACE_WIDTH_CONSEQUENCE)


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

#define PHASE_TABLES_2D \
    const int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1}; \
    const int cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1}; \
    const real_t w[9] = {4.f / 9.f, 1.f / 9.f, 1.f / 9.f, 1.f / 9.f, 1.f / 9.f, \
                        1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f};

extern "C" __global__
void phase_extend_2d(const real_t* __restrict__ phase, const bool* __restrict__ fluid,
                     const int* __restrict__ face_kind, const real_t wetting, const int wx, const int wy,
                     real_t* __restrict__ extended)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    if (n >= wx * wy) return;
    if (fluid[n]) { extended[n] = phase[n]; return; }
    PHASE_TABLES_2D
    const int i = n / wy, j = n - (n / wy) * wy;
    const bool periodic_x = face_kind[0] == 4, periodic_y = face_kind[2] == 4;
    real_t total = 0.f, weight = 0.f;
#pragma unroll
    for (int q = 1; q < 9; ++q) {
        int ti = i + cx[q], tj = j + cy[q];
        if (ti < 0 || ti >= wx) {
            if (!periodic_x) continue;
            ti = wrap_axis(ti, wx);
        }
        if (tj < 0 || tj >= wy) {
            if (!periodic_y) continue;
            tj = wrap_axis(tj, wy);
        }
        const int s = ti * wy + tj;
        if (!fluid[s]) continue;
        total += w[q] * wetting_value(phase[s], wetting);
        weight += w[q];
    }
    extended[n] = weight > 0.f ? total / weight : 0.f;
}

extern "C" __global__
void phase_derivatives_2d(const real_t* __restrict__ extended, const bool* __restrict__ fluid,
                          const int* __restrict__ face_kind, const real_t wetting, const int wx, const int wy,
                          real_t* __restrict__ derivatives)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    const int n_cells = wx * wy;
    if (n >= n_cells) return;
    if (!fluid[n]) {
        derivatives[n] = 0.f; derivatives[n_cells + n] = 0.f; derivatives[2 * n_cells + n] = 0.f;
        return;
    }
    PHASE_TABLES_2D
    const int i = n / wy, j = n - (n / wy) * wy;
    const bool periodic_x = face_kind[0] == 4, periodic_y = face_kind[2] == 4;
    const real_t centre = extended[n];
    real_t gx = 0.f, gy = 0.f, lap = 0.f;
#pragma unroll
    for (int q = 1; q < 9; ++q) {
        int ti = i + cx[q], tj = j + cy[q];
        bool wall = false;
        if (ti < 0 || ti >= wx) {
            if (periodic_x) {
                ti = wrap_axis(ti, wx);
            } else {
                wall = wall || face_kind[ti >= wx ? 1 : 0] == 0;
                ti = ti < 0 ? 0 : wx - 1;
            }
        }
        if (tj < 0 || tj >= wy) {
            if (periodic_y) {
                tj = wrap_axis(tj, wy);
            } else {
                wall = wall || face_kind[tj >= wy ? 3 : 2] == 0;
                tj = tj < 0 ? 0 : wy - 1;
            }
        }
        real_t value = extended[ti * wy + tj];
        if (wall) value = wetting_value(value, wetting);
        gx += 3.f * w[q] * cx[q] * value;
        gy += 3.f * w[q] * cy[q] * value;
        lap += 6.f * w[q] * (value - centre);
    }
    derivatives[n] = gx;
    derivatives[n_cells + n] = gy;
    derivatives[2 * n_cells + n] = lap;
}

__device__ __forceinline__ real_t sharpened_2d(const real_t* __restrict__ phase, const real_t* __restrict__ derivatives,
                                              const int c, const int axis, const int n_cells, const real_t sharpen)
{
    const real_t gx = derivatives[c], gy = derivatives[n_cells + c];
    real_t norm = sqrtf(gx * gx + gy * gy);
    norm = norm > 1e-12f ? norm : 1.f;
    const real_t p = fminf(fmaxf(phase[c], 0.f), 1.f);
    return p * (1.f - p) * sharpen / norm * derivatives[axis * n_cells + c];
}

__device__ __forceinline__ real_t face_flux_2d(const real_t* __restrict__ phase, const real_t* __restrict__ velocity,
                                              const real_t* __restrict__ derivatives, const int lo, const int hi,
                                              const int axis, const int n_cells, const real_t mobility,
                                              const real_t sharpen)
{
    const real_t phi_lo = phase[lo], phi_hi = phase[hi];
    const real_t u = 0.5f * (velocity[lo] + velocity[hi]);
    const real_t psi = 0.5f * (sharpened_2d(phase, derivatives, lo, axis, n_cells, sharpen)
                              + sharpened_2d(phase, derivatives, hi, axis, n_cells, sharpen));
    return 0.5f * (phi_lo + phi_hi) * u + mobility * (psi - (phi_hi - phi_lo));
}

extern "C" __global__
void phase_advance_2d(const real_t* __restrict__ phase, const real_t* __restrict__ velocity_x,
                      const real_t* __restrict__ velocity_y, const real_t* __restrict__ derivatives,
                      const bool* __restrict__ fluid, const int* __restrict__ face_kind, const real_t mobility,
                      const real_t sharpen, const int wx, const int wy, real_t* __restrict__ phase_out)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    const int n_cells = wx * wy;
    if (n >= n_cells) return;
    if (!fluid[n]) { phase_out[n] = 0.f; return; }
    const int i = n / wy, j = n - (n / wy) * wy;
    const int index[2] = {i, j};
    const int size[2] = {wx, wy};
    const int stride[2] = {wy, 1};
    real_t outflow = 0.f;
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const real_t* velocity = a ? velocity_y : velocity_x;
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
                    flux = (kind == 0 || kind == 1) ? 0.f : phase[n] * velocity[n];
                    outflow += side ? flux : -flux;
                    continue;
                }
            }
            const int s = n + (t - index[a]) * stride[a];
            if (!fluid[s]) continue;
            flux = side ? face_flux_2d(phase, velocity, derivatives, n, s, a, n_cells, mobility, sharpen)
                        : face_flux_2d(phase, velocity, derivatives, s, n, a, n_cells, mobility, sharpen);
            outflow += side ? flux : -flux;
        }
    }
    phase_out[n] = phase[n] - outflow;
}
'''


# ---- numpy twins (the kernels' arithmetic in the dtype of the phase; np.float32 only where it is exact) ----
def _wetting_host(phi, wetting):
    clipped = np.clip(phi, np.float32(0.0), np.float32(1.0))
    return phi + phi.dtype.type(wetting) * clipped * (np.float32(1.0) - clipped)


_NEIGHBOURS = {}   # (shape, kinds, offset) -> _neighbour_host result (the twins' index maps, built once)


def _neighbour_host(shape, kinds, offset):
    """(flat index of the target cell (periodic wrapped, else clamped), inside (no clamp), crossed wall) per window
    cell for the link offset (cached per window shape and face kinds)."""
    key = (tuple(shape), tuple(kinds), tuple(offset))
    if key not in _NEIGHBOURS:
        if len(_NEIGHBOURS) > 256:
            _NEIGHBOURS.clear()
        grids = np.indices(shape)
        targets, inside, wall = [], np.ones(shape, dtype=bool), np.zeros(shape, dtype=bool)
        for a in range(2):
            t = grids[a] + offset[a]
            out = (t < 0) | (t >= shape[a])
            if kinds[2 * a] == FACE_PERIODIC:
                t = np.mod(t, shape[a])
            else:
                inside &= ~out
                wall |= ((t < 0) & (kinds[2 * a] == FACE_WALL)) | ((t >= shape[a]) & (kinds[2 * a + 1] == FACE_WALL))
                t = np.clip(t, 0, shape[a] - 1)
            targets.append(t)
        _NEIGHBOURS[key] = (np.ravel_multi_index(targets, shape), inside, wall)
    return _NEIGHBOURS[key]


def _phase_extend_host(phase, fluid, face_kind, wetting, wx, wy, extended):
    shape = (int(wx), int(wy))
    kinds = [int(value) for value in face_kind]
    flat_phase, flat_fluid = phase.reshape(-1), fluid.reshape(-1)
    real = phase.dtype.type
    total = np.zeros(shape, dtype=real)
    weight = np.zeros(shape, dtype=real)
    for offset, link_weight in _LINKS:
        target, inside, _ = _neighbour_host(shape, kinds, offset)
        counted = inside & flat_fluid[target]
        total += np.where(counted, real(link_weight) * _wetting_host(flat_phase[target], wetting),
                          np.float32(0.0))
        weight += np.where(counted, real(link_weight), np.float32(0.0))
    solid = np.where(weight > 0.0, total / np.where(weight > 0.0, weight, np.float32(1.0)), np.float32(0.0))
    extended.reshape(shape)[...] = np.where(fluid.reshape(shape), phase.reshape(shape), solid)


def _phase_derivatives_host(extended, fluid, face_kind, wetting, wx, wy, derivatives):
    shape = (int(wx), int(wy))
    kinds = [int(value) for value in face_kind]
    flat = extended.reshape(-1)
    centre = extended.reshape(shape)
    real = extended.dtype.type
    gradient = [np.zeros(shape, dtype=real) for _ in range(2)]
    laplacian = np.zeros(shape, dtype=real)
    for offset, link_weight in _LINKS:
        target, _, wall = _neighbour_host(shape, kinds, offset)
        value = flat[target]
        value = np.where(wall, _wetting_host(value, wetting), value)
        for a in range(2):
            if offset[a]:
                gradient[a] += real(3.0 * link_weight * offset[a]) * value
        laplacian += real(6.0 * link_weight) * (value - centre)
    out = derivatives.reshape((N_PHASE_DERIVATIVES,) + shape)
    fluid_cells = fluid.reshape(shape)
    for index, values in enumerate((*gradient, laplacian)):
        out[index] = np.where(fluid_cells, values, np.float32(0.0))


def _sharpened_host(phase, derivatives, axis, sharpen):
    gx, gy = derivatives[0], derivatives[1]
    norm = np.sqrt(gx * gx + gy * gy)
    norm = np.where(norm > norm.dtype.type(_NORM_FLOOR), norm, np.float32(1.0))
    clipped = np.clip(phase, np.float32(0.0), np.float32(1.0))
    return clipped * (np.float32(1.0) - clipped) * phase.dtype.type(sharpen) / norm * derivatives[axis]


def _phase_advance_host(phase, velocity_x, velocity_y, derivatives, fluid, face_kind, mobility, sharpen, wx, wy,
                        phase_out):
    shape = (int(wx), int(wy))
    kinds = [int(value) for value in face_kind]
    phi = phase.reshape(shape)
    der = derivatives.reshape((N_PHASE_DERIVATIVES,) + shape)
    fluid_cells = fluid.reshape(shape)
    mobility, half = phase.dtype.type(mobility), np.float32(0.5)
    outflow = np.zeros(shape, dtype=phase.dtype)
    for a, velocity in enumerate((velocity_x.reshape(shape), velocity_y.reshape(shape))):
        psi = _sharpened_host(phi, der, a, sharpen)
        for side in (0, 1):
            offset = [0, 0]
            offset[a] = 1 if side else -1
            target, inside, _ = _neighbour_host(shape, kinds, offset)
            boundary = ~inside
            neighbour_fluid = inside & fluid_cells.reshape(-1)[target]
            phi_s, u_s, psi_s = phi.reshape(-1)[target], velocity.reshape(-1)[target], psi.reshape(-1)[target]
            lo_phi, hi_phi = (phi, phi_s) if side else (phi_s, phi)
            lo_u, hi_u = (velocity, u_s) if side else (u_s, velocity)
            lo_psi, hi_psi = (psi, psi_s) if side else (psi_s, psi)
            flux = (half * (lo_phi + hi_phi) * (half * (lo_u + hi_u))
                    + mobility * (half * (lo_psi + hi_psi) - (hi_phi - lo_phi)))
            closed = kinds[2 * a + side] in (FACE_WALL, FACE_SLIP)
            edge = np.float32(0.0) if closed else phi * velocity
            flux = np.where(boundary, edge, np.where(neighbour_fluid, flux, np.float32(0.0)))
            outflow += flux if side else -flux
    phase_out.reshape(shape)[...] = np.where(fluid_cells, phi - outflow, np.float32(0.0))


phase_extend_2d = real_raw_twin('fluid.phase_extend_2d', _PHASE_SOURCE, 'phase_extend_2d', _phase_extend_host,
                                float_literals=True)
phase_derivatives_2d = real_raw_twin('fluid.phase_derivatives_2d', _PHASE_SOURCE, 'phase_derivatives_2d',
                                     _phase_derivatives_host, float_literals=True)
phase_advance_2d = real_raw_twin('fluid.phase_advance_2d', _PHASE_SOURCE, 'phase_advance_2d', _phase_advance_host,
                                 float_literals=True)
