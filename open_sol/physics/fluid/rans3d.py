"""Standard k-epsilon RANS of FluidPhysics3D (fluid_flow_3d turbulence_model 'k_epsilon', steady or transient) with
equilibrium wall functions on the wall faces, lattice units (dx = dt = 1): one fused kernel per lattice step
(core.kernels raw twin: RawKernel + numpy twin), coupled to the lattice step through the eddy viscosity nu_t (the step
kernel's TURBULENCE 3: tau+ = 1/2 + 3 (nu + nu_t) per cell) and a wall-shear force.

Per fluid cell:
- wall function: on each wall face next to the cell (the lattice step treats wall faces as free slip) u_tau of the
  wall-parallel velocity U at y1 = dx/2 from the log law U / u_tau = ln(E y1 u_tau / nu) / kappa (fixed point, six
  passes from the linear law), the linear law u_tau = sqrt(nu U / y1) below the crossover y+; the wall stress enters as
  the force density -u_tau^2 U_par / |U_par| / dx (exact momentum balance: the wall drag is rho u_tau^2 per area). Wall
  cells hold k = u_tau^2 / sqrt(C_mu), eps = u_tau^3 / (kappa y1) (so nu_t = kappa u_tau y1).
- strain |S| = sqrt(2 S:S) from central differences of the velocity (wall / slip faces mirror the normal component,
  inlet / pressure faces zero gradient, solid neighbours -u: no slip halfway).
- mode 0 (mixing length, the start of the march): nu_t = l^2 |S| with the mixing-length l^2 of the solver.
- mode 2 (initialization): mode 0 plus k = nu_t |S| / sqrt(C_mu), eps = nu_t |S|^2 (local equilibrium P = eps).
- mode 1 (transport): dk/dt + u.grad k = div((nu + nu_t / sigma_k) grad k) + P - eps, deps/dt + u.grad eps =
  div((nu + nu_t / sigma_e) grad eps) + (C1 P - C2 eps) eps / k, P = min(nu_t |S|^2, P_max eps), nu_t = C_mu k^2 /
  eps: upwind advection in the advective form, face diffusivities of the mean nu_t, the sinks implicit; a local
  pseudo time step min(1, CFL / sum of the coefficients) per cell (positive, steady state independent of it: steady
  RANS only).
- mode 3 (URANS, transient runs): the same transport in physical time: one update advances p[15] lattice time units
  (1 / the solver's sub-steps per lattice step) with the same neighbour fluxes, point-implicit (the cell's own k / eps
  and the sinks implicit, the neighbours explicit: positive at any step, time-accurate while p[15] x the coefficient sum
  <= ~1); the largest coefficient sum of the launch goes to clamped[1] (float bits, atomicMax) for the solver's
  sub-step count.
Zero flux through wall / slip faces and solids, zero gradient through pressure faces; periodic wraps.
nu_t is capped at nu_t_max (counted in the step's clamp counter)."""
import math

import numpy as np

from ...core.backend import cp
from ...core.kernels import raw_twin
from .lattice import FACE_PERIODIC, FACE_SLIP, FACE_WALL

C_MU = 0.09
C_EPS1 = 1.44
C_EPS2 = 1.92
SIGMA_K = 1.0
SIGMA_EPS = 1.3
LOG_LAW_B = 5.2                # u+ = ln(y+) / kappa + B (E = exp(kappa B))
PRODUCTION_LIMIT = 20.0        # P <= 20 eps (the usual production limiter: stagnation regions)
K_FLOOR = 1e-14                # lattice k and eps floors: nu_t of the floors ~1e-11, negligible
EPS_FLOOR = 1e-18
NU_T_MAX = 2.0                 # lattice eddy viscosity cap (tau+ <= ~6.5)
KE_CFL = 0.9                   # local pseudo time step: CFL / sum of the advection-diffusion coefficients
WALL_FUNCTION_PASSES = 6       # fixed-point passes of the log law (contraction kappa / u+ ~ 0.03)
N_KE_PARAMS = 16
KE_MODE_MIXING, KE_MODE_TRANSPORT, KE_MODE_INITIALIZE, KE_MODE_URANS = 0, 1, 2, 3


def log_law_crossover(kappa, b_constant=LOG_LAW_B):
    """y+ where the linear law u+ = y+ meets the log law u+ = ln(y+) / kappa + B (fixed point from 11)."""
    y_plus = 11.0
    for _ in range(100):
        y_plus = math.log(y_plus) / kappa + b_constant
    return y_plus


def ke_params(nu_lattice, kappa):
    """float32 params of ke_update: [0] nu, [1] C_mu, [2] C1, [3] C2, [4] sigma_k, [5] sigma_eps, [6] kappa, [7] ln E,
    [8] y1 (= 1/2), [9] k floor, [10] eps floor, [11] nu_t cap, [12] CFL, [13] production limit, [14] crossover y+;
    [15] the URANS sub-step (lattice time units, set by the solver; 0 here)."""
    params = np.zeros(N_KE_PARAMS, dtype=np.float32)
    params[:15] = (nu_lattice, C_MU, C_EPS1, C_EPS2, SIGMA_K, SIGMA_EPS, kappa, kappa * LOG_LAW_B, 0.5, K_FLOOR,
                   EPS_FLOOR, NU_T_MAX, KE_CFL, PRODUCTION_LIMIT, log_law_crossover(kappa))
    return params


_KE_SOURCE = r'''
__device__ __forceinline__ int ke_wrap(const int index, const int size)
{
    return index < 0 ? index + size : (index >= size ? index - size : index);
}

// u_tau of the wall-parallel speed U at distance y1: the linear law below the crossover y+, else the log law
__device__ __forceinline__ float friction_velocity(const float U, const float* __restrict__ p)
{
    if (!(U > 0.f)) return 0.f;
    float ut = sqrtf(p[0] * U / p[8]);
    if (p[8] * ut / p[0] <= p[14]) return ut;
#pragma unroll
    for (int pass = 0; pass < WALL_FUNCTION_PASSES; ++pass) ut = p[6] * U / (p[7] + logf(p[8] * ut / p[0]));
    return ut;
}

// velocity of the neighbour `step` along `axis` of fluid cell n = (i, j, k) for the strain: periodic wrap; beyond a
// wall / slip face the mirror image (normal component negated); beyond an inlet / pressure face the cell itself; a
// solid neighbour -u
__device__ void ke_neighbour_velocity(const float* __restrict__ vel, const bool* __restrict__ fluid,
                                      const int* __restrict__ face_kind, const int n, const int* idx,
                                      const int* size, const int axis, const int step, const int wy, const int wz,
                                      const int n_cells, float* u)
{
    int c[3] = {idx[0], idx[1], idx[2]};
    int t = c[axis] + step;
    if (t < 0 || t >= size[axis]) {
        const int kind = face_kind[2 * axis + (t >= size[axis] ? 1 : 0)];
        if (kind == 4) {
            t = ke_wrap(t, size[axis]);
        } else {
            for (int b = 0; b < 3; ++b) u[b] = vel[b * n_cells + n];
            if (kind == 0 || kind == 1) u[axis] = -u[axis];
            return;
        }
    }
    c[axis] = t;
    const int s = (c[0] * wy + c[1]) * wz + c[2];
    if (!fluid[s]) {
        for (int b = 0; b < 3; ++b) u[b] = -vel[b * n_cells + n];
        return;
    }
    for (int b = 0; b < 3; ++b) u[b] = vel[b * n_cells + s];
}

__device__ __forceinline__ float eddy_viscosity(const float k, const float eps, const float* __restrict__ p)
{
    return fminf(p[1] * k * k / eps, p[11]);
}

extern "C" __global__
void ke_update(const float* __restrict__ vel, const float* __restrict__ k_in, const float* __restrict__ eps_in,
               float* __restrict__ k_out, float* __restrict__ eps_out, float* __restrict__ nu_t,
               float* __restrict__ force_out, const float* __restrict__ body, const int force_stride,
               const bool* __restrict__ fluid, const int* __restrict__ face_kind,
               const float* __restrict__ length_sq, const float* __restrict__ p, const int mode, const int wx,
               const int wy, const int wz, unsigned int* __restrict__ clamped)
// clamped[0]: nu_t cap count; clamped[1] (mode 3): the largest coefficient sum (float bits)
{
    const int n = blockDim.x * blockIdx.x + threadIdx.x;
    const int n_cells = wx * wy * wz;
    if (n >= n_cells) return;
    if (!fluid[n]) {
        k_out[n] = 0.f; eps_out[n] = 0.f; nu_t[n] = 0.f;
        force_out[n] = 0.f; force_out[n_cells + n] = 0.f; force_out[2 * n_cells + n] = 0.f;
        return;
    }
    const int idx[3] = {n / (wy * wz), (n / wz) % wy, n % wz};
    const int size[3] = {wx, wy, wz};
    const int force_component = force_stride ? n_cells : 1;
    float f[3] = {body[n * force_stride], body[force_component + n * force_stride],
                  body[2 * force_component + n * force_stride]};
    const float u[3] = {vel[n], vel[n_cells + n], vel[2 * n_cells + n]};
    // wall functions of the wall faces next to the cell
    float wall_utau = -1.f;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int side = 0; side < 2; ++side) {
            const int t = idx[a] + (side ? 1 : -1);
            if ((t >= 0 && t < size[a]) || face_kind[2 * a + side] != 0) continue;
            float par[3] = {u[0], u[1], u[2]};
            par[a] = 0.f;
            const float speed = sqrtf(par[0] * par[0] + par[1] * par[1] + par[2] * par[2]);
            const float utau = friction_velocity(speed, p);
            if (speed > 0.f) {
                for (int b = 0; b < 3; ++b) f[b] -= utau * utau * par[b] / speed;
            }
            wall_utau = fmaxf(wall_utau, utau);
        }
    }
    force_out[n] = f[0]; force_out[n_cells + n] = f[1]; force_out[2 * n_cells + n] = f[2];
    // strain rate |S|^2 = 2 S:S of central differences
    float G[9];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        float up[3], um[3];
        ke_neighbour_velocity(vel, fluid, face_kind, n, idx, size, a, 1, wy, wz, n_cells, up);
        ke_neighbour_velocity(vel, fluid, face_kind, n, idx, size, a, -1, wy, wz, n_cells, um);
        for (int b = 0; b < 3; ++b) G[3 * a + b] = 0.5f * (up[b] - um[b]);
    }
    float strain_sq = 0.f;
#pragma unroll
    for (int a = 0; a < 3; ++a)
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const float e = G[3 * a + b] + G[3 * b + a];
            strain_sq += 0.5f * e * e;
        }
    const float strain = sqrtf(strain_sq);
    float k_new, eps_new, nut;
    if (wall_utau >= 0.f) {
        k_new = fmaxf(wall_utau * wall_utau / sqrtf(p[1]), p[9]);
        eps_new = fmaxf(wall_utau * wall_utau * wall_utau / (p[6] * p[8]), p[10]);
        nut = p[1] * k_new * k_new / eps_new;
    } else if (mode == 1 || mode == 3) {
        const float kP = k_in[n], eP = eps_in[n];
        const float nutP = eddy_viscosity(kP, eP, p);
        float flux_k = 0.f, flux_e = 0.f, coefficients = 0.f;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
#pragma unroll
            for (int side = 0; side < 2; ++side) {
                const int step = side ? 1 : -1;
                int c[3] = {idx[0], idx[1], idx[2]};
                int t = c[a] + step;
                if (t < 0 || t >= size[a]) {
                    if (face_kind[2 * a + side] != 4) continue;   // wall / slip / inlet / pressure: no flux term
                    t = ke_wrap(t, size[a]);
                }
                c[a] = t;
                const int s = (c[0] * wy + c[1]) * wz + c[2];
                if (!fluid[s]) continue;
                const float kN = k_in[s], eN = eps_in[s];
                const float nut_face = 0.5f * (nutP + eddy_viscosity(kN, eN, p));
                const float inflow = fmaxf(-0.5f * (u[a] + vel[a * n_cells + s]) * (float)step, 0.f);
                const float dk = p[0] + nut_face / p[4];
                const float de = p[0] + nut_face / p[5];
                flux_k += (dk + inflow) * (kN - kP);
                flux_e += (de + inflow) * (eN - eP);
                coefficients += fmaxf(dk, de) + inflow;
            }
        }
        float dtau;
        if (mode == 3) {
            dtau = p[15];
            atomicMax(clamped + 1, __float_as_uint(coefficients));
        } else {
            dtau = fminf(1.f, p[12] / fmaxf(coefficients, 1e-30f));
        }
        const float production = fminf(nutP * strain_sq, p[13] * eP);
        const float rate = eP / kP;
        k_new = fmaxf((kP + dtau * (flux_k + production)) / (1.f + dtau * rate), p[9]);
        eps_new = fmaxf((eP + dtau * (flux_e + p[2] * rate * production)) / (1.f + dtau * p[3] * rate), p[10]);
        nut = p[1] * k_new * k_new / eps_new;
    } else {
        nut = length_sq[n] * strain;
        if (mode == 2) {
            k_new = fmaxf(nut * strain / sqrtf(p[1]), p[9]);
            eps_new = fmaxf(nut * strain_sq, p[10]);
        } else {
            k_new = k_in[n];
            eps_new = eps_in[n];
        }
    }
    if (nut > p[11]) { nut = p[11]; atomicAdd(clamped, 1u); }
    k_out[n] = k_new;
    eps_out[n] = eps_new;
    nu_t[n] = nut;
}
'''.replace('WALL_FUNCTION_PASSES', str(WALL_FUNCTION_PASSES))


# ---- numpy twin (the kernel's arithmetic, vectorised over the window) ----
def friction_velocity_host(speed, p):
    """u_tau of the wall-parallel speed (float32 arrays; the kernel's friction_velocity)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        linear = np.sqrt(p[0] * speed / p[8])
        ut = linear
        for _ in range(WALL_FUNCTION_PASSES):
            ut = p[6] * speed / (p[7] + np.log(p[8] * ut / p[0]))
        result = np.where(p[8] * linear / p[0] <= p[14], linear, ut)
    return np.where(speed > 0.0, result, np.float32(0.0)).astype(np.float32)


_SHIFTS = {}   # (shape, kinds, axis, step) -> _shifted_index result (the twin's index maps, built once)


def _shifted_index(shape, kinds, axis, step):
    """(flat neighbour index (periodic wrap, else clamped), inside or periodic, beyond-face kind or -1) per cell
    (cached per window shape and face kinds)."""
    key = (tuple(shape), tuple(kinds), axis, step)
    if key not in _SHIFTS:
        if len(_SHIFTS) > 64:
            _SHIFTS.clear()
        _SHIFTS[key] = _build_shifted_index(shape, kinds, axis, step)
    return _SHIFTS[key]


def _build_shifted_index(shape, kinds, axis, step):
    grids = list(np.indices(shape))
    t = grids[axis] + step
    out = (t < 0) | (t >= shape[axis])
    face = 2 * axis + (1 if step > 0 else 0)
    if kinds[face] == FACE_PERIODIC:
        grids[axis] = np.mod(t, shape[axis])
        return np.ravel_multi_index(grids, shape), np.ones(shape, dtype=bool), np.full(shape, -1)
    grids[axis] = np.clip(t, 0, shape[axis] - 1)
    return np.ravel_multi_index(grids, shape), ~out, np.where(out, kinds[face], -1)


def _ke_neighbour_velocity_host(vel, fluid, kinds, shape, axis, step):
    target, inside, beyond = _shifted_index(shape, kinds, axis, step)
    flat = vel.reshape(3, -1)
    neighbour = np.stack([flat[b][target] for b in range(3)])
    neighbour_fluid = fluid.reshape(-1)[target]
    own = vel.copy()
    mirrored = own.copy()
    mirrored[axis] = -mirrored[axis]
    mirror_face = (beyond == FACE_WALL) | (beyond == FACE_SLIP)
    result = np.where(inside & neighbour_fluid, neighbour, np.where(inside, -own, own))
    return np.where(~inside & mirror_face, mirrored, result)


def _ke_update_host(vel, k_in, eps_in, k_out, eps_out, nu_t, force_out, body, force_stride, fluid, face_kind,
                    length_sq, p, mode, wx, wy, wz, clamped):
    shape = (int(wx), int(wy), int(wz))
    kinds = [int(value) for value in face_kind]
    vel = vel.reshape((3,) + shape)
    fluid = fluid.reshape(shape)
    p = np.asarray(p, dtype=np.float32)
    half, one, zero = np.float32(0.5), np.float32(1.0), np.float32(0.0)
    if int(force_stride):
        force = [component.copy() for component in body.reshape((3,) + shape)]
    else:
        flat = body.reshape(-1)
        force = [np.full(shape, flat[b], dtype=np.float32) for b in range(3)]
    wall_utau = np.full(shape, -1.0, dtype=np.float32)
    for a in range(3):
        for side in range(2):
            if kinds[2 * a + side] != FACE_WALL:
                continue
            edge = np.zeros(shape, dtype=bool)
            index = [slice(None)] * 3
            index[a] = -1 if side else 0
            edge[tuple(index)] = True
            par = vel.copy()
            par[a] = zero
            speed = np.sqrt(par[0] * par[0] + par[1] * par[1] + par[2] * par[2])
            utau = friction_velocity_host(speed, p)
            moving = edge & (speed > 0.0)
            with np.errstate(divide='ignore', invalid='ignore'):
                for b in range(3):
                    force[b] = np.where(moving, force[b] - utau * utau * par[b] / speed, force[b])
            wall_utau = np.where(edge, np.maximum(wall_utau, utau), wall_utau)
    gradient = [[None] * 3 for _ in range(3)]
    for a in range(3):
        up = _ke_neighbour_velocity_host(vel, fluid, kinds, shape, a, 1)
        um = _ke_neighbour_velocity_host(vel, fluid, kinds, shape, a, -1)
        for b in range(3):
            gradient[a][b] = half * (up[b] - um[b])
    strain_sq = np.zeros(shape, dtype=np.float32)
    for a in range(3):
        for b in range(3):
            e = gradient[a][b] + gradient[b][a]
            strain_sq = strain_sq + half * e * e
    strain = np.sqrt(strain_sq)
    k_prev, e_prev = k_in.reshape(shape), eps_in.reshape(shape)
    sqrt_cmu = np.sqrt(p[1])
    with np.errstate(divide='ignore', invalid='ignore'):
        wall_k = np.maximum(wall_utau * wall_utau / sqrt_cmu, p[9])
        wall_e = np.maximum(wall_utau * wall_utau * wall_utau / (p[6] * p[8]), p[10])
        mode = int(mode)
        if mode in (KE_MODE_TRANSPORT, KE_MODE_URANS):
            nut_p = np.minimum(p[1] * k_prev * k_prev / e_prev, p[11])
            flux_k = np.zeros(shape, dtype=np.float32)
            flux_e = np.zeros(shape, dtype=np.float32)
            coefficients = np.zeros(shape, dtype=np.float32)
            for a in range(3):
                for side in range(2):
                    step = 1 if side else -1
                    target, inside, _ = _shifted_index(shape, kinds, a, step)
                    valid = inside & fluid.reshape(-1)[target]
                    k_n, e_n = k_prev.reshape(-1)[target], e_prev.reshape(-1)[target]
                    nut_face = half * (nut_p + np.minimum(p[1] * k_n * k_n / e_n, p[11]))
                    inflow = np.maximum(-half * (vel[a] + vel[a].reshape(-1)[target]) * np.float32(step), zero)
                    dk = p[0] + nut_face / p[4]
                    de = p[0] + nut_face / p[5]
                    flux_k = np.where(valid, flux_k + (dk + inflow) * (k_n - k_prev), flux_k)
                    flux_e = np.where(valid, flux_e + (de + inflow) * (e_n - e_prev), flux_e)
                    coefficients = np.where(valid, coefficients + np.maximum(dk, de) + inflow, coefficients)
            if mode == KE_MODE_URANS:
                dtau = p[15]
                interior = fluid & ~(wall_utau >= 0.0)
                if interior.any():
                    largest = clamped[1:2].view(np.float32)
                    largest[0] = max(float(largest[0]), float(coefficients[interior].max()))
            else:
                dtau = np.minimum(one, p[12] / np.maximum(coefficients, np.float32(1e-30)))
            production = np.minimum(nut_p * strain_sq, p[13] * e_prev)
            rate = e_prev / k_prev
            k_new = np.maximum((k_prev + dtau * (flux_k + production)) / (one + dtau * rate), p[9])
            e_new = np.maximum((e_prev + dtau * (flux_e + p[2] * rate * production)) / (one + dtau * p[3] * rate),
                               p[10])
            nut = p[1] * k_new * k_new / e_new
        else:
            nut = length_sq.reshape(shape) * strain
            if mode == KE_MODE_INITIALIZE:
                k_new = np.maximum(nut * strain / sqrt_cmu, p[9])
                e_new = np.maximum(nut * strain_sq, p[10])
            else:
                k_new, e_new = k_prev.copy(), e_prev.copy()
        wall = wall_utau >= 0.0
        k_new = np.where(wall, wall_k, k_new)
        e_new = np.where(wall, wall_e, e_new)
        nut = np.where(wall, p[1] * wall_k * wall_k / wall_e, nut)
    capped = fluid & (nut > p[11])
    clamped[0] += int(np.count_nonzero(capped))
    nut = np.minimum(nut, p[11])
    for target, values in ((k_out, k_new), (eps_out, e_new), (nu_t, nut)):
        target.reshape(shape)[...] = np.where(fluid, values, zero)
    out = force_out.reshape((3,) + shape)
    for b in range(3):
        out[b] = np.where(fluid, force[b], zero)


ke_update = raw_twin('fluid.ke_update', cp.RawKernel(_KE_SOURCE, 'ke_update'), _ke_update_host)
