"""D2Q9 lattice step of the two-fluid FluidPhysics (solver_phase, laminar_flow multiphase 'phase_field'): the
velocity-based phase-field lattice Boltzmann step (Fakhari et al. 2017) as its own kernel twin (lbm_phase_step, RawKernel
+ numpy twin), compiled with lattice.py's device helpers (face rules) so the shared lbm_trt_step stays untouched.

Per fluid cell, from the phase phi (phase_field.py: phi = 1 the material, 0 the second fluid) and its derivatives (d/dx,
d/dy, Laplacian of the wetting-extended phase): clipped c = clip(phi, 0, 1), lattice density rho = c + (1 - c) r (r =
rho2 / rho1), TRT rates of the dynamic viscosity linear in c (tau+ - 1/2 = (c o1 + (1 - c) r o2) / rho, o = 3 nu dt /
dx^2 of each fluid, magic 3/16 per cell). The populations carry p* = p / (rho c_s^2) (the density deviation slot) and
u; the force density F = external + mu_phi grad phi + rho g - p* c_s^2 grad rho, mu_phi = 4 beta phi (phi - 1)(phi -
1/2) - kappa lap phi, acceleration a0 = F / rho, u0 = m + a0 / 2; the viscous correction of the density gradient v =
-(1 - omega+ / 2)(1 - r) / rho Pi . grad phi from the Guo-corrected non-equilibrium moment Pi of u0; then a = a0 + v,
u = u0 + v / 2 and the TRT collision with Guo forcing of a (lbm_trt_step's arithmetic with F -> a). model_params
(N_PHASE_PARAMS float32, solver_phase._phase_params per dt): [0] r, [1] 4 beta = 48 sigma_lat / W, [2] kappa = 3
sigma_lat W / 2, [3] / [4] gravity g_x / g_y dt^2 / dx, [5] / [6] o1 / o2, [7] unused.

Differences from lbm_trt_step: no Bouzidi links (conformal boundaries are refused with a phase field), no store modes
for the macros (every step stores u and p* on every fluid cell: the phase advance reads u), populations float32 only
(no half_storage), no pressure faces (the face rule's neighbour velocities would need the neighbours' phase forces:
solver_phase refuses them, the numpy twin raises). store_mode STORE_PUBLISHED fuses lattice_to_physical with the
pressure p* c_s^2 rho1 rho(phi) (mass_density = rho1 per cell). A face-rule change in lattice.py reaches this kernel
through STEP_HELPERS_SOURCE and the numpy twin through _face_link_values."""
import numpy as np

from ...core.backend import cp
from ...core.half_storage import storage_preamble
from ...core.kernels import raw_twin
from .lattice import (_CX, _CY, _OPPOSITE, _PAIR_FIRST, _WEIGHTS32, FACE_PERIODIC, FACE_PRESSURE, N_DIRECTIONS,
                      STEP_HELPERS_SOURCE, STORE_PUBLISHED, _face_link_values, _padded, _publish_window_host,
                      _shifted, _stride_expanded)

N_PHASE_PARAMS = 8

_PHASE_STEP_SOURCE = r'''
extern "C" __global__
void lbm_phase_step(const pop_t* __restrict__ g_in, pop_t* __restrict__ g_out,
                    float* __restrict__ velocity_x, float* __restrict__ velocity_y,
                    float* __restrict__ density_deviation, const bool* __restrict__ fluid,
                    const float* __restrict__ force_x, const float* __restrict__ force_y,
                    const int* __restrict__ face_kind, const float* __restrict__ face_values,
                    const int wx, const int wy, const int face_length, const int force_stride,
                    const float* __restrict__ phase, const float* __restrict__ phase_derivatives,
                    const float* __restrict__ model_params, const int store_mode,
                    float* __restrict__ published_x, float* __restrict__ published_y,
                    float* __restrict__ published_speed, float* __restrict__ published_pressure,
                    const float* __restrict__ mass_density, const int field_ny, const int window_x0,
                    const int window_y0, const float velocity_scale, const float pressure_scale)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    const int n_cells = wx * wy;
    if (n >= n_cells) return;
    const int i = n / wy;
    const int j = n - i * wy;
    if (!fluid[n]) {
        if (store_mode == 2) {
            const int f = (i + window_x0) * field_ny + j + window_y0;
            published_x[f] = 0.f; published_y[f] = 0.f; published_speed[f] = 0.f; published_pressure[f] = 0.f;
        }
        return;
    }
    const int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    const int cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    const int opposite[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
    const float w[9] = {4.f / 9.f, 1.f / 9.f, 1.f / 9.f, 1.f / 9.f, 1.f / 9.f,
                        1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f};
    const bool periodic_x = face_kind[0] == 4;
    const bool periodic_y = face_kind[2] == 4;
    // two-fluid properties of the clipped phase
    const float phase_raw = phase[n];
    const float phase_clipped = fminf(fmaxf(phase_raw, 0.f), 1.f);
    const float density_ratio = model_params[0];
    const float rho = phase_clipped + (1.f - phase_clipped) * density_ratio;
    const float tau_offset = (phase_clipped * model_params[5]
                              + (1.f - phase_clipped) * density_ratio * model_params[6]) / rho;
    const float wp = 1.f / (0.5f + tau_offset);
    const float wm = 1.f / (0.5f + 0.1875f / tau_offset);
    float g[9];
#pragma unroll
    for (int q = 0; q < 9; ++q) {
        int si = i - cx[q];
        int sj = j - cy[q];
        if (periodic_x) si = wrap_once(si, wx);
        if (periodic_y) sj = wrap_once(sj, wy);
        if (si >= 0 && si < wx && sj >= 0 && sj < wy) {
            const int s = si * wy + sj;
            g[q] = fluid[s] ? POP_LOAD(g_in[q * n_cells + s]) : POP_LOAD(g_in[opposite[q] * n_cells + n]);
        } else {
            g[q] = face_link(g_in, velocity_x, velocity_y, fluid, force_x, force_y, force_stride, face_kind,
                             face_values, wp, q, i, j, si, sj, n, wx, wy, face_length, periodic_x, periodic_y);
        }
    }
    float deviation = 0.f, momentum_x = 0.f, momentum_y = 0.f;
#pragma unroll
    for (int q = 0; q < 9; ++q) {
        deviation += g[q];
        momentum_x += cx[q] * g[q];
        momentum_y += cy[q] * g[q];
    }
    // forces over rho (deviation = p*), then the viscous correction from the non-equilibrium moment of u0
    const float dphase_x = phase_derivatives[n];
    const float dphase_y = phase_derivatives[n_cells + n];
    const float chemical = model_params[1] * phase_raw * (phase_raw - 1.f) * (phase_raw - 0.5f)
                           - model_params[2] * phase_derivatives[2 * n_cells + n];
    const float interface_force = chemical - deviation / 3.f * (1.f - density_ratio);
    const float ax0 = (force_x[n * force_stride] + interface_force * dphase_x + rho * model_params[3]) / rho;
    const float ay0 = (force_y[n * force_stride] + interface_force * dphase_y + rho * model_params[4]) / rho;
    const float ux0 = momentum_x + 0.5f * ax0;
    const float uy0 = momentum_y + 0.5f * ay0;
    const float third = deviation / 3.f;
    const float pxx = g[1] + g[3] + g[5] + g[6] + g[7] + g[8] - third - ux0 * ux0 + ax0 * ux0;
    const float pyy = g[2] + g[4] + g[5] + g[6] + g[7] + g[8] - third - uy0 * uy0 + ay0 * uy0;
    const float pxy = g[5] - g[6] + g[7] - g[8] - ux0 * uy0 + 0.5f * (ax0 * uy0 + ay0 * ux0);
    const float viscous = -(1.f - 0.5f * wp) * (1.f - density_ratio) / rho;
    const float vx = viscous * (pxx * dphase_x + pxy * dphase_y);
    const float vy = viscous * (pxy * dphase_x + pyy * dphase_y);
    const float fx = ax0 + vx;
    const float fy = ay0 + vy;
    const float ux = ux0 + 0.5f * vx;
    const float uy = uy0 + 0.5f * vy;
    const float u_squared = ux * ux + uy * uy;
    const float u_dot_force = ux * fx + uy * fy;
    const float force_scale_plus = 1.f - 0.5f * wp;
    const float force_scale_minus = 1.f - 0.5f * wm;
    g_out[n] = POP_STORE(g[0] - wp * (g[0] - w[0] * (deviation - 1.5f * u_squared))
                         + force_scale_plus * w[0] * (-3.f * u_dot_force));
    const int pair_first[4] = {1, 2, 5, 6};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q = pair_first[k];
        const int o = opposite[q];
        const float cu = cx[q] * ux + cy[q] * uy;
        const float cf = cx[q] * fx + cy[q] * fy;
        const float equilibrium_plus = w[q] * (deviation + 4.5f * cu * cu - 1.5f * u_squared);
        const float equilibrium_minus = w[q] * 3.f * cu;
        const float relax_plus = -wp * (0.5f * (g[q] + g[o]) - equilibrium_plus)
                                 + force_scale_plus * w[q] * (9.f * cu * cf - 3.f * u_dot_force);
        const float relax_minus = -wm * (0.5f * (g[q] - g[o]) - equilibrium_minus)
                                  + force_scale_minus * w[q] * 3.f * cf;
        g_out[q * n_cells + n] = POP_STORE(g[q] + relax_plus + relax_minus);
        g_out[o * n_cells + n] = POP_STORE(g[o] + relax_plus - relax_minus);
    }
    velocity_x[n] = ux;
    velocity_y[n] = uy;
    density_deviation[n] = deviation;
    if (store_mode == 2) {   // lattice_to_physical of this cell, pressure p* c_s^2 rho1 rho(phi)
        const int f = (i + window_x0) * field_ny + j + window_y0;
        const float scaled_x = ux * velocity_scale;
        const float scaled_y = uy * velocity_scale;
        published_x[f] = scaled_x;
        published_y[f] = scaled_y;
        published_speed[f] = sqrtf(scaled_x * scaled_x + scaled_y * scaled_y);
        published_pressure[f] = deviation * pressure_scale * (mass_density[n] * rho);
    }
}
'''


def phase_rates_host(phase, model_params):
    """(lattice density rho, omega+, omega-) per cell of the kernel's two-fluid properties (float32)."""
    one, half = np.float32(1.0), np.float32(0.5)
    clipped = np.clip(phase, np.float32(0.0), one)
    ratio = model_params[0]
    rho = clipped + (one - clipped) * ratio
    offset = (clipped * model_params[5] + (one - clipped) * ratio * model_params[6]) / rho
    return rho, one / (half + offset), one / (half + np.float32(0.1875) / offset)


def _gather_host(populations, fluid, kinds, face_values, velocity_x, velocity_y, wx, wy):
    """Post-streaming populations (9, wx, wy) of the kernel's gather: pull from fluid neighbours, halfway bounce-back
    off solids, the face rules (lattice._face_link_values) where a link leaves the window."""
    periodic_x, periodic_y = bool(kinds[0] == FACE_PERIODIC), bool(kinds[2] == FACE_PERIODIC)
    padded = _padded(populations, periodic_x, periodic_y)
    padded_fluid = _padded(fluid, periodic_x, periodic_y)
    rows, columns = np.arange(wx), np.arange(wy)
    gathered = np.empty((N_DIRECTIONS, wx, wy), dtype=np.float32)
    for q in range(N_DIRECTIONS):
        cx, cy = _CX[q], _CY[q]
        gathered[q] = np.where(_shifted(padded_fluid, -cx, -cy, wx, wy), _shifted(padded[q], -cx, -cy, wx, wy),
                               populations[_OPPOSITE[q]])
        out_rows = np.zeros(wx, dtype=bool) if periodic_x else (rows - cx < 0) | (rows - cx >= wx)
        out_columns = np.zeros(wy, dtype=bool) if periodic_y else (columns - cy < 0) | (columns - cy >= wy)
        face_i, face_j = np.nonzero(fluid & (out_rows[:, None] | out_columns[None, :]))
        if face_i.size:
            # no pressure faces: the neighbour velocities and rates of the pressure rule are never read
            gathered[q, face_i, face_j] = _face_link_values(q, populations, fluid, None, kinds, face_values,
                                                            velocity_x, velocity_y, None, face_i, face_j, wx, wy,
                                                            periodic_x, periodic_y)
    return gathered


def _phase_step_host(g_in, g_out, velocity_x, velocity_y, density_deviation, fluid, force_x, force_y, face_kind,
                     face_values, wx, wy, face_length, force_stride, phase, phase_derivatives, model_params,
                     store_mode, published_x, published_y, published_speed, published_pressure, mass_density,
                     field_ny, window_x0, window_y0, velocity_scale, pressure_scale):
    """numpy twin of lbm_phase_step (same arguments and float32 arithmetic order)."""
    wx, wy = int(wx), int(wy)
    kinds = np.asarray(face_kind, dtype=np.int64)
    if (kinds == FACE_PRESSURE).any():
        raise ValueError('lbm_phase_step takes no pressure faces (solver_phase refuses them with a phase field)')
    force_x, force_y = (_stride_expanded(array, force_stride, wx, wy) for array in (force_x, force_y))
    params = np.asarray(model_params, dtype=np.float32)
    one, half, third_factor = np.float32(1.0), np.float32(0.5), np.float32(3.0)
    ratio = params[0]
    rho, wp, wm = phase_rates_host(phase, params)
    g = _gather_host(g_in, fluid, kinds, face_values, velocity_x, velocity_y, wx, wy)
    deviation = g[0]
    for q in range(1, N_DIRECTIONS):
        deviation = deviation + g[q]
    momentum_x = g[1] - g[3] + g[5] - g[6] - g[7] + g[8]
    momentum_y = g[2] - g[4] + g[5] + g[6] - g[7] - g[8]
    dphase_x, dphase_y, laplacian = phase_derivatives[0], phase_derivatives[1], phase_derivatives[2]
    chemical = params[1] * phase * (phase - one) * (phase - half) - params[2] * laplacian
    interface_force = chemical - deviation / third_factor * (one - ratio)
    ax0 = (force_x + interface_force * dphase_x + rho * params[3]) / rho
    ay0 = (force_y + interface_force * dphase_y + rho * params[4]) / rho
    ux0 = momentum_x + half * ax0
    uy0 = momentum_y + half * ay0
    third = deviation / third_factor
    diagonal = g[5] + g[6] + g[7] + g[8]
    pxx = g[1] + g[3] + diagonal - third - ux0 * ux0 + ax0 * ux0
    pyy = g[2] + g[4] + diagonal - third - uy0 * uy0 + ay0 * uy0
    pxy = g[5] - g[6] + g[7] - g[8] - ux0 * uy0 + half * (ax0 * uy0 + ay0 * ux0)
    viscous = -(one - half * wp) * (one - ratio) / rho
    vx = viscous * (pxx * dphase_x + pxy * dphase_y)
    vy = viscous * (pxy * dphase_x + pyy * dphase_y)
    fx, fy = ax0 + vx, ay0 + vy
    ux, uy = ux0 + half * vx, uy0 + half * vy
    u_squared = ux * ux + uy * uy
    u_dot_force = ux * fx + uy * fy
    force_scale_plus = one - half * wp
    force_scale_minus = one - half * wm

    def store(q, value):
        g_out[q][fluid] = value[fluid]

    w0 = _WEIGHTS32[0]
    store(0, g[0] - wp * (g[0] - w0 * (deviation - np.float32(1.5) * u_squared))
          + force_scale_plus * w0 * (-third_factor * u_dot_force))
    for q in _PAIR_FIRST:
        o, cx, cy, weight = _OPPOSITE[q], _CX[q], _CY[q], _WEIGHTS32[q]
        cu = cx * ux + cy * uy
        cf = cx * fx + cy * fy
        equilibrium_plus = weight * (deviation + 4.5 * cu * cu - 1.5 * u_squared)
        equilibrium_minus = weight * 3.0 * cu
        relax_plus = (-wp * (0.5 * (g[q] + g[o]) - equilibrium_plus)
                      + force_scale_plus * weight * (9.0 * cu * cf - 3.0 * u_dot_force))
        relax_minus = -wm * (0.5 * (g[q] - g[o]) - equilibrium_minus) + force_scale_minus * weight * 3.0 * cf
        store(q, g[q] + relax_plus + relax_minus)
        store(o, g[o] + relax_plus - relax_minus)
    velocity_x[fluid] = ux[fluid]
    velocity_y[fluid] = uy[fluid]
    density_deviation[fluid] = deviation[fluid]
    if int(store_mode) == STORE_PUBLISHED:
        _publish_window_host(velocity_x, velocity_y, density_deviation, fluid, mass_density * rho, store_mode,
                             published_x, published_y, published_speed, published_pressure, window_x0, window_y0,
                             velocity_scale, pressure_scale)


_PHASE_STEP_KERNEL = []


def phase_step_kernel():
    """lbm_phase_step twin (core.kernels raw_twin: RawKernel + numpy twin; float32 populations, no Bouzidi), built and
    registered on first use."""
    if not _PHASE_STEP_KERNEL:
        source = ('#define BOUZIDI 0\n' + storage_preamble('single', 'pop_t', 'POP_LOAD', 'POP_STORE')
                  + STEP_HELPERS_SOURCE + _PHASE_STEP_SOURCE)
        _PHASE_STEP_KERNEL.append(raw_twin('fluid.lbm_phase_step', cp.RawKernel(source, 'lbm_phase_step'),
                                           _phase_step_host))
    return _PHASE_STEP_KERNEL[0]
