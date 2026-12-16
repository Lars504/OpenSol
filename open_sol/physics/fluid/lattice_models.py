"""D2Q9 model step of FluidModelPhysics (solver_models.py, laminar_flow): the lbm_trt_step of lattice.py (same gather,
face rules, Bouzidi links, store modes, He-Luo / Guo / TRT arithmetic) with a local relaxation per cell (turbulence
closures: Smagorinsky LES, mixing length, the k-epsilon eddy viscosity; or a generalized Newtonian viscosity: power
law, Carreau, Bingham-Papanastasiou) or a porous medium (POROUS: the Guo-Zhao generalized model with per-cell porosity
and diagonal (anisotropic) Darcy / Forchheimer drag). The 2D counterpart of lattice3d's TURBULENCE / VISCOSITY_MODEL /
POROUS step (same constants, closed forms and passes). core.kernels raw twin: RawKernel + numpy twin (no numba twin:
the cpu backend runs the numpy twin), stepper precision 'single' only (no half_storage)."""
import numpy as np

from ...core.backend import cp
from ...core.half_storage import storage_preamble
from ...core.kernels import raw_twin
from .lattice import (_CX, _CY, _OPPOSITE, _PAIR_FIRST, _WEIGHTS32, FACE_PERIODIC, FACE_PRESSURE, N_DIRECTIONS,
                      STEP_HELPERS_SOURCE, _face_link_values, _padded, _publish_window_host, _shifted,
                      _stride_expanded)
from .lattice3d import POROUS_NEWTON_PASSES

N_POROUS_VALUES_2D = 4   # porous argument per cell: lattice drag D_x, D_y, Forchheimer E, porosity eps

# Kernel extras after the lbm_trt_step arguments: omega_effective (wx, wy) float32 = the rate each cell relaxed with in
# the latest step (written by every LOCAL_RELAXATION step, read back lagged by the pressure faces' TRT shear term and
# the GNF fixed point's first guess), turbulence_field (wx, wy) = l^2 [cells^2] of mixing_length or the lattice eddy
# viscosity nu_t of k-epsilon (TURBULENCE 3, rans3d.ke_update), model_params (solver3d.N_MODEL_PARAMS: [0] C_s^2,
# [1] / [2] the tau+ clamp, [3:6] the GNF constants), clamped (uint32 counter of clamped cell-steps), porous
# (N_POROUS_VALUES_2D, wx, wy) = (D_x, D_y, E, eps). Arguments a variant does not read are 1-element placeholders.
# The local tau+ (closed form of tau = tau0 + 3 l^2 |S(tau)| with |S| = 3 Q / (sqrt(2) tau), Q = |Pi_neq|; the GNF
# fixed point) and the porous macros are lattice3d's arithmetic with the 2D moments; a change there changes this
# kernel and _model_step_host in one edit.
_MODEL_STEP_SOURCE = STEP_HELPERS_SOURCE + r'''
extern "C" __global__
void lbm_model_step(const pop_t* __restrict__ g_in, pop_t* __restrict__ g_out,
                    float* __restrict__ velocity_x, float* __restrict__ velocity_y,
                    float* __restrict__ density_deviation, const bool* __restrict__ fluid,
                    const float* __restrict__ omega_plus, const float* __restrict__ omega_minus,
                    const float* __restrict__ force_x, const float* __restrict__ force_y,
                    const int* __restrict__ face_kind, const float* __restrict__ face_values,
                    const int wx, const int wy, const int face_length,
                    const int* __restrict__ wall_row, const float* __restrict__ wall_fraction,
                    const int relaxation_stride, const int force_stride, const int store_mode,
                    float* __restrict__ published_x, float* __restrict__ published_y,
                    float* __restrict__ published_speed, float* __restrict__ published_pressure,
                    const float* __restrict__ mass_density, const int field_ny, const int window_x0,
                    const int window_y0, const float velocity_scale, const float pressure_scale,
                    float* __restrict__ omega_effective, const float* __restrict__ turbulence_field,
                    const float* __restrict__ model_params, unsigned int* __restrict__ clamped,
                    const float* __restrict__ porous)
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
    float wp = omega_plus[n * relaxation_stride];
    float wm = omega_minus[n * relaxation_stride];
#if LOCAL_RELAXATION
    const float face_omega = omega_effective[n];   // the rate of the previous step (pressure faces' shear term)
#else
    const float face_omega = wp;
#endif
    float g[9];
#pragma unroll
    for (int q = 0; q < 9; ++q) {
        int si = i - cx[q];
        int sj = j - cy[q];
        if (periodic_x) si = wrap_once(si, wx);
        if (periodic_y) sj = wrap_once(sj, wy);
        if (si >= 0 && si < wx && sj >= 0 && sj < wy) {
            const int s = si * wy + sj;
            if (fluid[s]) {
                g[q] = POP_LOAD(g_in[q * n_cells + s]);
            } else {
                const float bounce = POP_LOAD(g_in[opposite[q] * n_cells + n]);
#if BOUZIDI
                g[q] = bouzidi_link(g_in, fluid, wall_row, wall_fraction, q, i, j, n, wx, wy, periodic_x, periodic_y,
                                    bounce);
#else
                g[q] = bounce;
#endif
            }
        } else {
            g[q] = face_link(g_in, velocity_x, velocity_y, fluid, force_x, force_y, force_stride, face_kind,
                             face_values, face_omega, q, i, j, si, sj, n, wx, wy, face_length, periodic_x,
                             periodic_y);
        }
    }
    float deviation = 0.f, momentum_x = 0.f, momentum_y = 0.f;
#pragma unroll
    for (int q = 0; q < 9; ++q) {
        deviation += g[q];
        momentum_x += cx[q] * g[q];
        momentum_y += cy[q] * g[q];
    }
#if POROUS
    // Guo-Zhao generalized LBM, diagonal permeability (lattice3d's POROUS branch in 2D): v = m + eps G / 2,
    // u_a = v_a / (b_a + c s), b_a = 1 + D_a / 2, c = E / 2, s = |u| from the closed form of the mean b, then
    // POROUS_NEWTON Newton passes; total force a_a = eps G_a - (D_a + E s) u_a, 1/eps on the second-order terms
    const float eps = porous[3 * n_cells + n];
    const float drag_x = porous[n];
    const float drag_y = porous[n_cells + n];
    const float bx = 1.f + 0.5f * drag_x;
    const float by = 1.f + 0.5f * drag_y;
    const float half_inertial = 0.5f * porous[2 * n_cells + n];
    const float gx = force_x[n * force_stride];
    const float gy = force_y[n * force_stride];
    const float vx = momentum_x + 0.5f * eps * gx;
    const float vy = momentum_y + 0.5f * eps * gy;
    const float v_norm = sqrtf(vx * vx + vy * vy);
    const float b_mean = 0.5f * (bx + by);
    float speed = 2.f * v_norm / (b_mean + sqrtf(b_mean * b_mean + 4.f * half_inertial * v_norm));
#pragma unroll
    for (int pass = 0; pass < POROUS_NEWTON; ++pass) {
        const float qx = 1.f / (bx + half_inertial * speed);
        const float qy = 1.f / (by + half_inertial * speed);
        const float wx2 = vx * vx * qx * qx, wy2 = vy * vy * qy * qy;
        const float u_norm = sqrtf(wx2 + wy2);
        const float slope = u_norm > 0.f ? 1.f + half_inertial * (wx2 * qx + wy2 * qy) / u_norm : 1.f;
        speed = fmaxf(speed - (speed - u_norm) / slope, 0.f);
    }
    const float ux = vx / (bx + half_inertial * speed);
    const float uy = vy / (by + half_inertial * speed);
    const float inertial_drag = 2.f * half_inertial * speed;
    const float fx = eps * gx - (drag_x + inertial_drag) * ux;
    const float fy = eps * gy - (drag_y + inertial_drag) * uy;
    const float inverse_porosity = 1.f / eps;
#else
    const float fx = force_x[n * force_stride];
    const float fy = force_y[n * force_stride];
    const float ux = momentum_x + 0.5f * fx;
    const float uy = momentum_y + 0.5f * fy;
    const float inverse_porosity = 1.f;
#endif
    const float u_squared = ux * ux + uy * uy;
    const float u_dot_force = ux * fx + uy * fy;
#if LOCAL_RELAXATION
    {
        // Q = |Pi| of the Guo-corrected non-equilibrium second moment Pi = sum c c g - dev/3 I - u u + (a u + u a) / 2
        const float third = deviation / 3.f;
        const float pxx = g[1] + g[3] + g[5] + g[6] + g[7] + g[8] - third - ux * ux + fx * ux;
        const float pyy = g[2] + g[4] + g[5] + g[6] + g[7] + g[8] - third - uy * uy + fy * uy;
        const float pxy = g[5] - g[6] + g[7] - g[8] - ux * uy + 0.5f * (fx * uy + fy * ux);
        const float pi_norm = sqrtf(pxx * pxx + pyy * pyy + 2.f * pxy * pxy);
        float tau = 1.f / wp;
#if TURBULENCE == 3
        tau += 3.f * turbulence_field[n];   // k-epsilon: the lattice eddy viscosity of ke_update
#elif TURBULENCE
        const float length_sq = TURBULENCE == 1 ? model_params[0] : turbulence_field[n];
        tau = 0.5f * (tau + sqrtf(tau * tau + 25.455844f * length_sq * pi_norm));
#endif
#if VISCOSITY_MODEL
        {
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
    g_out[n] = POP_STORE(g[0] - wp * (g[0] - w[0] * (deviation - 1.5f * u_squared * inverse_porosity))
                         + force_scale_plus * w[0] * (-3.f * u_dot_force * inverse_porosity));
    const int pair_first[4] = {1, 2, 5, 6};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q = pair_first[k];
        const int o = opposite[q];
        const float cu = cx[q] * ux + cy[q] * uy;
        const float cf = cx[q] * fx + cy[q] * fy;
        const float equilibrium_plus = w[q] * (deviation + 4.5f * cu * cu * inverse_porosity
                                               - 1.5f * u_squared * inverse_porosity);
        const float equilibrium_minus = w[q] * 3.f * cu;
        const float relax_plus = -wp * (0.5f * (g[q] + g[o]) - equilibrium_plus)
                                 + force_scale_plus * w[q] * (9.f * cu * cf - 3.f * u_dot_force) * inverse_porosity;
        const float relax_minus = -wm * (0.5f * (g[q] - g[o]) - equilibrium_minus)
                                  + force_scale_minus * w[q] * 3.f * cf;
        g_out[q * n_cells + n] = POP_STORE(g[q] + relax_plus + relax_minus);
        g_out[o * n_cells + n] = POP_STORE(g[o] + relax_plus - relax_minus);
    }
    if (store_mode != 0 || i == 0 || i == wx - 1 || j == 0 || j == wy - 1) {
        velocity_x[n] = ux;
        velocity_y[n] = uy;
        density_deviation[n] = deviation;
    }
    if (store_mode == 2) {
        const int f = (i + window_x0) * field_ny + j + window_y0;
        const float scaled_x = ux * velocity_scale;
        const float scaled_y = uy * velocity_scale;
        published_x[f] = scaled_x;
        published_y[f] = scaled_y;
        published_speed[f] = sqrtf(scaled_x * scaled_x + scaled_y * scaled_y);
        published_pressure[f] = deviation * pressure_scale * mass_density[n];
    }
}
'''


# ---- numpy twin (vectorised over the window; lattice._step_host's gather, lattice3d's model arithmetic) ----
def _gather_host(populations, fluid, kinds, face_values, velocity_x, velocity_y, face_omega, force_x, force_y,
                 wall_row, wall_fraction, bouzidi, periodic_x, periodic_y):
    """(9, wx, wy) float32 pulled populations of lbm_model_step (lattice._step_host's gather: halfway / Bouzidi links
    off solids, the face rules with the pressure faces' TRT shear term at face_omega)."""
    wx, wy = fluid.shape
    lattice_velocity = None
    if (kinds == FACE_PRESSURE).any():
        g = populations
        lattice_velocity = (g[1] - g[3] + g[5] - g[6] - g[7] + g[8] - 0.5 * force_x,
                            g[2] - g[4] + g[5] + g[6] - g[7] - g[8] - 0.5 * force_y)
    padded = _padded(populations, periodic_x, periodic_y)
    padded_fluid = _padded(fluid, periodic_x, periodic_y)
    if bouzidi:
        has_row = wall_row >= 0
        link_fractions = wall_fraction.reshape(-1, N_DIRECTIONS - 1)[np.maximum(wall_row, 0)]
    rows, columns = np.arange(wx), np.arange(wy)
    gathered = np.empty((N_DIRECTIONS, wx, wy), dtype=np.float32)
    for q in range(N_DIRECTIONS):
        cx, cy, opposite = _CX[q], _CY[q], _OPPOSITE[q]
        bounce = populations[opposite]
        wall = bounce
        if bouzidi and q:
            delta = link_fractions[..., q - 1]
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                far = (0.5 / delta) * bounce + (1.0 - 0.5 / delta) * populations[q]
            upstream = _shifted(padded[opposite], cx, cy, wx, wy)
            near = np.where(_shifted(padded_fluid, cx, cy, wx, wy),
                            2.0 * delta * bounce + (1.0 - 2.0 * delta) * upstream, bounce)
            wall = np.where(has_row, np.where(delta >= 0.5, far, near), bounce)
        gathered[q] = np.where(_shifted(padded_fluid, -cx, -cy, wx, wy), _shifted(padded[q], -cx, -cy, wx, wy), wall)
        out_rows = np.zeros(wx, dtype=bool) if periodic_x else (rows - cx < 0) | (rows - cx >= wx)
        out_columns = np.zeros(wy, dtype=bool) if periodic_y else (columns - cy < 0) | (columns - cy >= wy)
        face_i, face_j = np.nonzero(fluid & (out_rows[:, None] | out_columns[None, :]))
        if face_i.size:
            gathered[q, face_i, face_j] = _face_link_values(
                q, populations, fluid, lattice_velocity, kinds, face_values, velocity_x, velocity_y, face_omega,
                face_i, face_j, wx, wy, periodic_x, periodic_y)
    return gathered


def porous_macros_host_2d(g, force_x, force_y, porous):
    """(velocity x, y, total force x, y, 1 / porosity) of the POROUS branch (Guo-Zhao, diagonal permeability; the 2D
    lattice3d.porous_macros_host): porous = (D_x, D_y, E, eps) per cell."""
    one, half, two = np.float32(1.0), np.float32(0.5), np.float32(2.0)
    momentum_x = g[1] - g[3] + g[5] - g[6] - g[7] + g[8]
    momentum_y = g[2] - g[4] + g[5] + g[6] - g[7] - g[8]
    eps = porous[3]
    bx, by = one + half * porous[0], one + half * porous[1]
    half_inertial = half * porous[2]
    vx, vy = momentum_x + half * eps * force_x, momentum_y + half * eps * force_y
    v_norm = np.sqrt(vx * vx + vy * vy)
    b_mean = half * (bx + by)
    speed = two * v_norm / (b_mean + np.sqrt(b_mean * b_mean + np.float32(4.0) * half_inertial * v_norm))
    for _ in range(POROUS_NEWTON_PASSES):
        qx, qy = one / (bx + half_inertial * speed), one / (by + half_inertial * speed)
        wx2, wy2 = vx * vx * qx * qx, vy * vy * qy * qy
        u_norm = np.sqrt(wx2 + wy2)
        with np.errstate(divide='ignore', invalid='ignore'):
            slope = np.where(u_norm > 0.0, one + half_inertial * (wx2 * qx + wy2 * qy) / u_norm, one)
        speed = np.maximum(speed - (speed - u_norm) / slope, np.float32(0.0))
    ux, uy = vx / (bx + half_inertial * speed), vy / (by + half_inertial * speed)
    inertial_drag = two * half_inertial * speed
    return (ux, uy, eps * force_x - (porous[0] + inertial_drag) * ux, eps * force_y - (porous[1] + inertial_drag) * uy,
            one / eps)


def strain_norm_host_2d(g, deviation, ux, uy, fx, fy):
    """Q = |Pi| of the Guo-corrected non-equilibrium second moment (the kernel's LOCAL_RELAXATION block)."""
    third = deviation / np.float32(3.0)
    pxx = g[1] + g[3] + g[5] + g[6] + g[7] + g[8] - third - ux * ux + fx * ux
    pyy = g[2] + g[4] + g[5] + g[6] + g[7] + g[8] - third - uy * uy + fy * uy
    pxy = g[5] - g[6] + g[7] - g[8] - ux * uy + np.float32(0.5) * (fx * uy + fy * ux)
    return np.sqrt(pxx * pxx + pyy * pyy + np.float32(2.0) * pxy * pxy)


def _model_step_host(turbulence, viscosity_model, porous_media, bouzidi):
    """numpy twin of lbm_model_step for one (TURBULENCE, VISCOSITY_MODEL, POROUS, BOUZIDI) variant."""
    from .lattice3d import _local_rates_host   # the local tau+ arithmetic (dimension free)
    local = bool(turbulence or viscosity_model)

    def lbm_model_step_host(g_in, g_out, velocity_x, velocity_y, density_deviation, fluid, omega_plus, omega_minus,
                            force_x, force_y, face_kind, face_values, wx, wy, face_length, wall_row, wall_fraction,
                            relaxation_stride, force_stride, store_mode, published_x, published_y, published_speed,
                            published_pressure, mass_density, field_ny, window_x0, window_y0, velocity_scale,
                            pressure_scale, omega_effective, turbulence_field, model_params, clamped, porous):
        wx, wy = int(wx), int(wy)
        wp, wm = (_stride_expanded(array, relaxation_stride, wx, wy) for array in (omega_plus, omega_minus))
        force_x, force_y = (_stride_expanded(array, force_stride, wx, wy) for array in (force_x, force_y))
        kinds = np.asarray(face_kind, dtype=np.int64)
        periodic_x, periodic_y = bool(kinds[0] == FACE_PERIODIC), bool(kinds[2] == FACE_PERIODIC)
        effective = omega_effective.reshape(wx, wy) if local else None
        g = _gather_host(g_in, fluid, kinds, face_values, velocity_x, velocity_y, effective if local else wp,
                         force_x, force_y, wall_row, wall_fraction, bouzidi, periodic_x, periodic_y)
        deviation = g[0]
        for q in range(1, N_DIRECTIONS):
            deviation = deviation + g[q]
        if porous_media:
            ux, uy, fx, fy, inverse_porosity = porous_macros_host_2d(
                g, force_x, force_y, porous.reshape(N_POROUS_VALUES_2D, wx, wy))
        else:
            fx, fy = force_x, force_y
            ux = g[1] - g[3] + g[5] - g[6] - g[7] + g[8] + 0.5 * fx
            uy = g[2] - g[4] + g[5] + g[6] - g[7] - g[8] + 0.5 * fy
            inverse_porosity = np.float32(1.0)
        if local:
            pi_norm = strain_norm_host_2d(g, deviation, ux, uy, fx, fy)
            wp, wm = _local_rates_host(turbulence, viscosity_model, wp, effective, pi_norm,
                                       turbulence_field.reshape(wx, wy) if turbulence in (2, 3) else None,
                                       model_params, clamped, fluid)
            np.copyto(effective, wp, where=fluid)
        u_squared = ux * ux + uy * uy
        u_dot_force = ux * fx + uy * fy
        half = np.float32(0.5)
        scale_plus = np.float32(1.0) - half * wp
        scale_minus = np.float32(1.0) - half * wm
        w0 = _WEIGHTS32[0]
        g_out[0][fluid] = (g[0] - wp * (g[0] - w0 * (deviation - 1.5 * u_squared * inverse_porosity))
                           + scale_plus * w0 * (-3.0 * u_dot_force * inverse_porosity))[fluid]
        for q in _PAIR_FIRST:
            o, cx, cy, weight = _OPPOSITE[q], _CX[q], _CY[q], _WEIGHTS32[q]
            cu = cx * ux + cy * uy
            cf = cx * fx + cy * fy
            equilibrium_plus = weight * (deviation + 4.5 * cu * cu * inverse_porosity
                                         - 1.5 * u_squared * inverse_porosity)
            equilibrium_minus = weight * 3.0 * cu
            relax_plus = (-wp * (0.5 * (g[q] + g[o]) - equilibrium_plus)
                          + scale_plus * weight * (9.0 * cu * cf - 3.0 * u_dot_force) * inverse_porosity)
            relax_minus = -wm * (0.5 * (g[q] - g[o]) - equilibrium_minus) + scale_minus * weight * 3.0 * cf
            g_out[q][fluid] = (g[q] + relax_plus + relax_minus)[fluid]
            g_out[o][fluid] = (g[o] + relax_plus - relax_minus)[fluid]
        velocity_x[fluid] = ux[fluid]
        velocity_y[fluid] = uy[fluid]
        density_deviation[fluid] = deviation[fluid]
        _publish_window_host(velocity_x, velocity_y, density_deviation, fluid, mass_density, store_mode, published_x,
                             published_y, published_speed, published_pressure, window_x0, window_y0, velocity_scale,
                             pressure_scale)

    return lbm_model_step_host


_MODEL_STEP_KERNELS = {}


def model_step_kernel(turbulence=0, viscosity_model=0, porous_media=0, bouzidi=False):
    """lbm_model_step twin (RawKernel + numpy twin, precision 'single') of a turbulence closure (0 none, 1 Smagorinsky
    with l^2 = model_params[0], 2 mixing length with the per-cell l^2, 3 k-epsilon with the per-cell lattice nu_t, both
    in turbulence_field) or a generalized Newtonian viscosity (1 power law, 2 Carreau, 3 Bingham-Papanastasiou; not
    both), or porous media (porous_media 1: the per-cell (D_x, D_y, E, eps); no local relaxation with it), with the
    Bouzidi links read (bouzidi). Built and registered on first use."""
    key = (int(turbulence), int(viscosity_model), int(bool(porous_media)), bool(bouzidi))
    if key[0] and key[1]:
        raise ValueError(f'a model step takes a turbulence closure or a viscosity model, not both: got {key}')
    if key[2] and (key[0] or key[1]):
        raise ValueError(f'a porous model step takes no turbulence closure or viscosity model: got {key}')
    if not (key[0] or key[1] or key[2]):
        raise ValueError('a model step needs a closure, a viscosity model or porous media (else lattice.step_kernel)')
    if key not in _MODEL_STEP_KERNELS:
        defines = (f'#define TURBULENCE {key[0]}\n#define VISCOSITY_MODEL {key[1]}\n'
                   f'#define LOCAL_RELAXATION {int(bool(key[0] or key[1]))}\n#define POROUS {key[2]}\n'
                   f'#define POROUS_NEWTON {POROUS_NEWTON_PASSES}\n#define BOUZIDI {int(key[3])}\n')
        preamble = storage_preamble('single', 'pop_t', 'POP_LOAD', 'POP_STORE')
        name = (f'fluid.lbm_model_step_t{key[0]}_v{key[1]}' + ('_p1' if key[2] else '')
                + ('_bouzidi' if key[3] else ''))
        _MODEL_STEP_KERNELS[key] = raw_twin(name, cp.RawKernel(defines + preamble + _MODEL_STEP_SOURCE,
                                                               'lbm_model_step'),
                                            _model_step_host(*key))
    return _MODEL_STEP_KERNELS[key]
