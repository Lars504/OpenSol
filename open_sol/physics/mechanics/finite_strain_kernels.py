"""Device (CUDA) element kernels of the nonlinear solids (nonlinear_solid.py, nonlinear_solid3d.py on the gpu backend
with a cuDSS 'linear' solver): `FiniteStrainKernels` holds the point data of a fem.finite_strain[3d] assembler, the
material history and the Cauchy stress on the GPU, evaluates the internal force of a displacement (deformation gradient,
first Piola-Kirchhoff stress, trial history, atomic scatter) and, only when a tangent is factorised, the consistent
element tangents summed on the fixed pattern (fixed_pattern.DevicePatternCsr). CUDA twin of constitutive.py for every
model but linear_elastic, compiled per (dimension, nodes, rule points, hoop row, model). gpu only: cupy inside
functions."""
# finite_strain_force: one thread per element (points in a loop, arrays on its stack). finite_strain_tangent: one block
# per element (shared memory: physical gradients, the point records, A, w A G), blocks = sum_q w G^T A G by the lower
# triangle, mirrored (every A here is symmetric under (iJ) <-> (kL)). A point record is evaluated from the COMMITTED
# history at the displacement of the last force call, so no moduli are stored between the two.
# Rows of A: 3D F_iJ at 3 i + J; planar F_xx, F_xy, F_yx, F_yy (F_zz = 1 is constant); axisymmetric these and F_zz. The
# material code always works on the full 3 x 3 F: the 2D layouts are its zero pattern.
# State of a point (NS doubles, committed and trial copies swapped by commit()): the history (j2: plastic strain 6,
# equivalent plastic strain, back stress 6; creep: creep strain 6, equivalent creep strain; hyperelastic: none), then
# the Cauchy stress 6 [Pa]. Symmetric tensors in the order xx, yy, zz, yz, xz, xy, tensor (not engineering) components.
#
# Tangents A_iJkL = dP_iJ / dF_kL, with T = F^-T (dT_iJ / dF_kL = -T_iL T_kJ, dJ / dF_kL = J T_kL):
# neo-Hookean, P = mu (F - T) + lambda ln J T:
#   A = mu d_ik d_JL + (mu - lambda ln J) T_iL T_kJ + lambda T_iJ T_kL
# Mooney-Rivlin, a = 2 c10 J^-2/3, b = 2 c01 J^-4/3, C = F^T F, B = F F^T, H = I1 F - F C (dI1 = 2 F, dI2 = 2 H),
# P = a (F - I1 / 3 T) + b (H - 2/3 I2 T) + kappa (J - 1) J T:
#   A = (a + b I1) d_ik d_JL + (a I1 / 3 + 2/3 b I2 - kappa (J - 1) J) T_iL T_kJ
#       + (2/9 a I1 + 8/9 b I2 + kappa (2 J - 1) J) T_iJ T_kL - 2/3 a (F_iJ T_kL + T_iJ F_kL)
#       + b (2 F_iJ F_kL - d_ik C_JL - B_ik d_JL - F_iL F_kJ) - 4/3 b (H_iJ T_kL + T_iJ H_kL)
# J2 and creep (constitutive.py header), n the unit return direction:
#   A = (K - 2/3 G theta) d_iJ d_kL + G theta (d_ik d_JL + d_iL d_Jk) + s n_iJ n_kL,
#   s = -2 G theta_bar (J2) or 2 G 3 G (d / q_trial - c) (creep)
# Failures (inverted elements, unconverged creep returns) are counted into two extra entries of the force vector, so one
# download carries the force and the flags. A NaN displacement is no failure: it reaches the residual (as on the host).
import numpy as np

from . import constitutive

FORCE_THREADS = 64          # elements per block of the force kernel
FLAGS = 2                   # entries after the force vector: elements inverted, elements with a failed creep return
STRESS_SIZE = 6             # Cauchy stress entries of a point state
_HISTORY_SIZES = {'neo_hookean': 0, 'mooney_rivlin': 0, 'j2_plasticity': 13, 'norton_creep': 7, 'garofalo_creep': 7}
_MODEL_CODES = {'neo_hookean': 1, 'mooney_rivlin': 2, 'j2_plasticity': 3, 'norton_creep': 4, 'garofalo_creep': 5}
# constitutive.Parameters names of the kernel constants c0, c1, c2 (0 when the model has fewer)
_CONSTANTS = {'neo_hookean': (), 'mooney_rivlin': ('c10', 'c01', 'bulk_modulus'),
              'j2_plasticity': ('yield_stress', 'isotropic_hardening', 'kinematic_hardening'),
              'norton_creep': ('creep_coefficient', 'creep_exponent'),
              'garofalo_creep': ('creep_coefficient', 'creep_exponent', 'creep_reference_stress')}
KERNEL_MODELS = tuple(_MODEL_CODES)
_FULL_OF_SYMMETRIC = np.array([0, 5, 4, 5, 1, 3, 4, 3, 2])   # entry of a symmetric 6-vector at 3 i + j
# arithmetic per point (counted from the source; creep: ~6 Newton iterations with two pow, garofalo also sinh and cosh)
_MATERIAL_FLOPS = {'neo_hookean': 120, 'mooney_rivlin': 260, 'j2_plasticity': 130, 'norton_creep': 1500,
                   'garofalo_creep': 2500}
_ENTRY_FLOPS = {'neo_hookean': 10, 'mooney_rivlin': 35, 'j2_plasticity': 9, 'norton_creep': 9, 'garofalo_creep': 9}


def state_size(model) -> int:
    """Doubles per point of one state copy (history and Cauchy stress)."""
    return _HISTORY_SIZES[model] + STRESS_SIZE


def tangent_rows(dimension, hoop) -> int:
    """Rows of F a tangent carries: 9 (3D), 4 (planar) or 5 (axisymmetric)."""
    return 9 if dimension == 3 else (5 if hoop else 4)


def element_flops(dimension, n_local, points, hoop, model) -> tuple:
    """A priori arithmetic per element (force call, tangent call), counted from the kernels (the estimators' counts)."""
    columns, rows = dimension * n_local, tangent_rows(dimension, hoop)
    gradient = 2 * dimension * columns + (15 if dimension == 3 else 0) + (2 * n_local if hoop else 0)
    material = _MATERIAL_FLOPS[model]
    force = points * (2 * gradient + material)
    tangent = points * (gradient + 15 * n_local * (dimension == 3) + material + rows * rows * _ENTRY_FLOPS[model]
                        + 2 * dimension * rows * columns + dimension * columns * (columns + 1))
    return float(force), float(tangent)


def geometry_values(dimension, n_local, points, hoop) -> int:
    """Doubles per element of the kept point geometry and the two moduli (plus n_local int32 dofs)."""
    if dimension == 3:
        return 9 + points + 2
    return points * (2 * n_local + 1 + (n_local if hoop else 0)) + 2


def _tangent_threads(columns) -> int:
    return 64 if columns <= 12 else 256


_SOURCE = r"""
#define ND (DIM * NL)
#define NS (NH + 6)
#if DIM == 3
#define NR 9
#elif HOOP
#define NR 5
#else
#define NR 4
#endif
#define HYPERELASTIC (MODEL <= 2)
#define CREEP (MODEL >= 4)
#define CREEP_MAX_ITERATIONS __CREEP_MAX_ITERATIONS__
#define CREEP_TOLERANCE __CREEP_TOLERANCE__
#define SQRT_3_2 1.2247448713915890491
#define SQRT_2_3 0.81649658092772603273
#if DIM == 3
__constant__ int ROW_I[9] = {0, 0, 0, 1, 1, 1, 2, 2, 2};
__constant__ int ROW_J[9] = {0, 1, 2, 0, 1, 2, 0, 1, 2};
#else
__constant__ int ROW_I[5] = {0, 0, 1, 1, 2};
__constant__ int ROW_J[5] = {0, 1, 0, 1, 2};
#endif
__constant__ int FULL_OF_SYMMETRIC[9] = {0, 5, 4, 5, 1, 3, 4, 3, 2};

struct Point {
    double P[9];        // first Piola-Kirchhoff stress at 3 i + J [Pa]
    double T[9];        // hyperelastic: F^-T; small strain: the unit return direction n
    double s[6];        // scalars of tangent_entry
#if MODEL == 2
    double F[9], H[9], C[9], B[9];
#endif
    int inverted, unconverged;
};

#if CREEP
// rate f(q) and slope df / dq of the equivalent creep strain (constitutive.creep_rate)
__device__ void creep_rate(double q, double coefficient, double exponent, double reference, double* rate, double* slope)
{
    if (q < 0.0) q = 0.0;
#if MODEL == 4
    const double base = q, growth = 1.0;
#else
    const double base = sinh(q / reference), growth = cosh(q / reference) / reference;
#endif
    const double power = (base > 0.0) ? pow(fmax(base, 1e-300), exponent - 1.0) : (exponent == 1.0 ? 1.0 : 0.0);
    *rate = coefficient * pow(base, exponent);
    *slope = coefficient * exponent * power * growth;
}
#endif

// F (9) and the committed state -> the trial state `next` (NS) and the record p (tangent scalars when want_tangent)
__device__ void material_point(const double* F, double bulk, double shear, double c0, double c1, double c2, double dt,
                               const double* old, double* next, Point* p, const bool want_tangent)
{
    p->inverted = 0;
    p->unconverged = 0;
#if HYPERELASTIC
    const double cofactor[9] = {
        F[4] * F[8] - F[5] * F[7], F[5] * F[6] - F[3] * F[8], F[3] * F[7] - F[4] * F[6],
        F[2] * F[7] - F[1] * F[8], F[0] * F[8] - F[2] * F[6], F[1] * F[6] - F[0] * F[7],
        F[1] * F[5] - F[2] * F[4], F[2] * F[3] - F[0] * F[5], F[0] * F[4] - F[1] * F[3]};
    const double volume = F[0] * cofactor[0] + F[1] * cofactor[1] + F[2] * cofactor[2];
    if (volume <= 0.0) {   // NaN goes on to the residual
        p->inverted = 1;
        for (int i = 0; i < 9; ++i) { p->P[i] = 0.0; p->T[i] = 0.0; }
        for (int i = 0; i < 6; ++i) { p->s[i] = 0.0; next[NH + i] = 0.0; }
#if MODEL == 2
        for (int i = 0; i < 9; ++i) { p->F[i] = 0.0; p->H[i] = 0.0; p->C[i] = 0.0; p->B[i] = 0.0; }
#endif
        return;
    }
    for (int i = 0; i < 9; ++i) p->T[i] = cofactor[i] / volume;
#if MODEL == 1
    const double lambda = bulk - 2.0 * shear / 3.0, pressure = lambda * log(volume);
    for (int i = 0; i < 9; ++i) p->P[i] = shear * (F[i] - p->T[i]) + pressure * p->T[i];
    p->s[0] = shear;
    p->s[1] = shear - pressure;
    p->s[2] = lambda;
#else
    const double power = pow(volume, -2.0 / 3.0);
    const double a = 2.0 * c0 * power, b = 2.0 * c1 * power * power, g = c2 * (volume - 1.0) * volume;
    double right[9];   // C_IJ = sum_k F_kI F_kJ
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) right[3 * i + j] = F[i] * F[j] + F[3 + i] * F[3 + j] + F[6 + i] * F[6 + j];
    const double first = right[0] + right[4] + right[8];
    double squares = 0.0;
    for (int i = 0; i < 9; ++i) squares += right[i] * right[i];
    const double second = 0.5 * (first * first - squares);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const int k = 3 * i + j;
            const double product = F[3 * i] * right[j] + F[3 * i + 1] * right[3 + j] + F[3 * i + 2] * right[6 + j];
            const double h = first * F[k] - product;
            p->P[k] = a * (F[k] - first / 3.0 * p->T[k]) + b * (h - 2.0 / 3.0 * second * p->T[k]) + g * p->T[k];
            if (want_tangent) {
                p->F[k] = F[k];
                p->H[k] = h;
                p->C[k] = right[k];
                p->B[k] = F[3 * i] * F[3 * j] + F[3 * i + 1] * F[3 * j + 1] + F[3 * i + 2] * F[3 * j + 2];
            }
        }
    p->s[0] = a + b * first;
    p->s[1] = a * first / 3.0 + 2.0 / 3.0 * b * second - g;
    p->s[2] = 2.0 / 9.0 * a * first + 8.0 / 9.0 * b * second + c2 * (2.0 * volume - 1.0) * volume;
    p->s[3] = 2.0 / 3.0 * a;
    p->s[4] = b;
    p->s[5] = 4.0 / 3.0 * b;
#endif
    // sigma = P F^T / J
    double* cauchy = next + NH;
    const double* P = p->P;
    cauchy[0] = (P[0] * F[0] + P[1] * F[1] + P[2] * F[2]) / volume;
    cauchy[1] = (P[3] * F[3] + P[4] * F[4] + P[5] * F[5]) / volume;
    cauchy[2] = (P[6] * F[6] + P[7] * F[7] + P[8] * F[8]) / volume;
    cauchy[3] = (P[3] * F[6] + P[4] * F[7] + P[5] * F[8]) / volume;
    cauchy[4] = (P[0] * F[6] + P[1] * F[7] + P[2] * F[8]) / volume;
    cauchy[5] = (P[0] * F[3] + P[1] * F[4] + P[2] * F[5]) / volume;
#else   // small strain: eps = sym(F - I), inelastic strain old[0..5]
    double deviator[6] = {F[0] - 1.0 - old[0], F[4] - 1.0 - old[1], F[8] - 1.0 - old[2],
                          0.5 * (F[5] + F[7]) - old[3], 0.5 * (F[2] + F[6]) - old[4], 0.5 * (F[1] + F[3]) - old[5]};
    const double volumetric = deviator[0] + deviator[1] + deviator[2];
    for (int i = 0; i < 3; ++i) deviator[i] -= volumetric / 3.0;
    for (int i = 0; i < 6; ++i) deviator[i] *= 2.0 * shear;   // the trial deviatoric stress
    double direction[6], stress[6], theta = 1.0, normal_scale = 0.0;
#if MODEL == 3   // c0 yield stress, c1 isotropic, c2 kinematic hardening; old: eps_p, alpha, back stress
    double squares = 0.0;
    for (int i = 0; i < 6; ++i) {
        direction[i] = deviator[i] - old[7 + i];
        squares += (i < 3 ? 1.0 : 2.0) * direction[i] * direction[i];
    }
    const double norm = sqrt(squares), safe_norm = norm > 0.0 ? norm : 1.0;
    const double overstress = norm - SQRT_2_3 * (c0 + c1 * old[6]), hardening = c1 + c2;
    double increment = 0.0;
    if (overstress > 1e-12 * c0) {
        increment = overstress / (2.0 * shear + 2.0 / 3.0 * hardening);
        theta = 1.0 - 2.0 * shear * increment / safe_norm;
        normal_scale = -2.0 * shear * (1.0 / (1.0 + hardening / (3.0 * shear)) - (1.0 - theta));
    }
    for (int i = 0; i < 6; ++i) {
        direction[i] /= safe_norm;
        stress[i] = deviator[i] - 2.0 * shear * increment * direction[i];
        next[i] = old[i] + increment * direction[i];
        next[7 + i] = old[7 + i] + 2.0 / 3.0 * c2 * increment * direction[i];
    }
    next[6] = old[6] + SQRT_2_3 * increment;
#else   // c0 creep coefficient, c1 exponent, c2 reference stress; old: eps_c, equivalent creep strain
    double squares = 0.0;
    for (int i = 0; i < 6; ++i) squares += (i < 3 ? 1.0 : 2.0) * deviator[i] * deviator[i];
    const double norm = sqrt(squares), safe_norm = norm > 0.0 ? norm : 1.0, trial = SQRT_3_2 * norm;
    double step = 0.0, flow = 0.0;
    if (trial > 0.0 && dt > 0.0) {
        const double limit = trial / (3.0 * shear);
        double rate, slope;
        int converged = 0;
        for (int iteration = 0; iteration < CREEP_MAX_ITERATIONS && !converged; ++iteration) {
            creep_rate(trial - 3.0 * shear * step, c0, c1, c2, &rate, &slope);
            const double change = -(step - dt * rate) / (1.0 + 3.0 * shear * dt * slope);
            step += change;
            if (step > limit) step = limit;
            converged = fabs(change) <= CREEP_TOLERANCE * fmax(step, 1e-300) + 1e-300;   // NaN: never
        }
        p->unconverged = !converged;
        theta = 1.0 - 3.0 * shear * step / trial;
        flow = 1.5 * step / trial;
        if (want_tangent) {
            creep_rate(trial - 3.0 * shear * step, c0, c1, c2, &rate, &slope);
            const double slope_term = dt * slope / (1.0 + 3.0 * shear * dt * slope);
            normal_scale = 2.0 * shear * 3.0 * shear * (step / trial - slope_term);
        }
    }
    for (int i = 0; i < 6; ++i) {
        direction[i] = deviator[i] / safe_norm;
        stress[i] = theta * deviator[i];
        next[i] = old[i] + flow * deviator[i];
    }
    next[6] = old[6] + step;
#endif
    for (int i = 0; i < 3; ++i) stress[i] += bulk * volumetric;
    for (int i = 0; i < 6; ++i) next[NH + i] = stress[i];
    for (int i = 0; i < 9; ++i) {
        p->P[i] = stress[FULL_OF_SYMMETRIC[i]];
        p->T[i] = direction[FULL_OF_SYMMETRIC[i]];
    }
    p->s[0] = bulk - 2.0 / 3.0 * shear * theta;
    p->s[1] = shear * theta;
    p->s[2] = normal_scale;
#endif
}

// A_iJkL of a point record (module header)
__device__ double tangent_entry(const Point& p, int i, int J, int k, int L)
{
    const int first = 3 * i + J, second = 3 * k + L;
#if HYPERELASTIC
    double value = p.s[1] * p.T[3 * i + L] * p.T[3 * k + J] + p.s[2] * p.T[first] * p.T[second];
    if (i == k && J == L) value += p.s[0];
#if MODEL == 2
    value -= p.s[3] * (p.F[first] * p.T[second] + p.T[first] * p.F[second]);
    value -= p.s[5] * (p.H[first] * p.T[second] + p.T[first] * p.H[second]);
    double part = 2.0 * p.F[first] * p.F[second] - p.F[3 * i + L] * p.F[3 * k + J];
    if (i == k) part -= p.C[3 * J + L];
    if (J == L) part -= p.B[3 * i + k];
    value += p.s[4] * part;
#endif
    return value;
#else
    double value = p.s[2] * p.T[first] * p.T[second];
    if (i == J && k == L) value += p.s[0];
    if (i == k && J == L) value += p.s[1];
    if (i == L && J == k) value += p.s[1];
    return value;
#endif
}

// table: 3D the reference gradients (NQ, NL, 3) of every element, 2D physical gradients (m, NQ, NL, 2)
#if DIM == 3
#define POINT_TABLE(e, q) (table + (q) * (NL * 3))
#else
#define POINT_TABLE(e, q) (table + ((e) * NQ + (q)) * (NL * 2))
#endif

extern "C" __global__ void finite_strain_force(
    const int* __restrict__ dofs, const double* __restrict__ table, const double* __restrict__ inverse,
    const double* __restrict__ weights, const double* __restrict__ hoop, const double* __restrict__ moduli,
    const double* __restrict__ displacement, const double* __restrict__ committed, double* __restrict__ trial,
    double* __restrict__ force, const double c0, const double c1, const double c2, const double dt,
    const long long n_vector, const int n_elements)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_elements) return;
    double u[ND], f[ND];
    for (int a = 0; a < NL; ++a)
        for (int c = 0; c < DIM; ++c) {
            u[a * DIM + c] = displacement[(long long)DIM * dofs[e * NL + a] + c];
            f[a * DIM + c] = 0.0;
        }
    int inverted = 0, unconverged = 0;
    for (int q = 0; q < NQ; ++q) {
        const double* gradients = POINT_TABLE(e, q);
        double F[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        for (int i = 0; i < DIM; ++i) {
            double d[DIM];   // d u_i / d xi_b (3D), d u_i / d X_b (2D)
            for (int b = 0; b < DIM; ++b) {
                d[b] = 0.0;
                for (int a = 0; a < NL; ++a) d[b] += u[a * DIM + i] * gradients[a * DIM + b];
            }
#if DIM == 3
            for (int J = 0; J < 3; ++J)
                F[3 * i + J] += d[0] * inverse[e * 9 + J] + d[1] * inverse[e * 9 + 3 + J]
                                + d[2] * inverse[e * 9 + 6 + J];
#else
            for (int J = 0; J < 2; ++J) F[3 * i + J] += d[J];
#endif
        }
#if HOOP
        const double* ring = hoop + (e * NQ + q) * NL;   // N_a / R
        for (int a = 0; a < NL; ++a) F[8] += ring[a] * u[a * DIM];
#endif
        Point p;
        const long long state = (e * NQ + q) * NS;
        material_point(F, moduli[2 * e], moduli[2 * e + 1], c0, c1, c2, dt, committed + state, trial + state, &p,
                       false);
        inverted |= p.inverted;
        unconverged |= p.unconverged;
        const double w = weights[e * NQ + q];
        for (int i = 0; i < DIM; ++i) {
            double pulled[DIM];   // w P_iJ (J^-1)_bJ (3D), w P_ib (2D)
#if DIM == 3
            for (int b = 0; b < 3; ++b)
                pulled[b] = w * (p.P[3 * i] * inverse[e * 9 + 3 * b] + p.P[3 * i + 1] * inverse[e * 9 + 3 * b + 1]
                                 + p.P[3 * i + 2] * inverse[e * 9 + 3 * b + 2]);
#else
            for (int b = 0; b < 2; ++b) pulled[b] = w * p.P[3 * i + b];
#endif
            for (int a = 0; a < NL; ++a)
                for (int b = 0; b < DIM; ++b) f[a * DIM + i] += pulled[b] * gradients[a * DIM + b];
        }
#if HOOP
        for (int a = 0; a < NL; ++a) f[a * DIM] += w * p.P[8] * ring[a];
#endif
    }
    for (int a = 0; a < NL; ++a)
        for (int c = 0; c < DIM; ++c) atomicAdd(&force[(long long)DIM * dofs[e * NL + a] + c], f[a * DIM + c]);
    if (inverted) atomicAdd(&force[n_vector], 1.0);
    if (unconverged) atomicAdd(&force[n_vector + 1], 1.0);
}

extern "C" __global__ void finite_strain_tangent(
    const int* __restrict__ dofs, const double* __restrict__ table, const double* __restrict__ inverse,
    const double* __restrict__ weights, const double* __restrict__ hoop, const double* __restrict__ moduli,
    const double* __restrict__ displacement, const double* __restrict__ committed, double* __restrict__ blocks,
    const double c0, const double c1, const double c2, const double dt, const double scale, const int n_elements)
{
    __shared__ double U[ND];
    __shared__ double G[NQ * NL * 3];          // d N_a / d X_J at 3 (q NL + a) + J; 2D: J = 2 is the hoop row N_a / R
    __shared__ double A[NQ * NR * NR];         // scale x w x moduli
    __shared__ double AG[NQ * NR * ND];
    __shared__ Point points[NQ];
    const long long e = blockIdx.x;
    if (e >= n_elements) return;   // uniform per block
    const int t = threadIdx.x, nt = blockDim.x;
    for (int i = t; i < ND; i += nt) U[i] = displacement[(long long)DIM * dofs[e * NL + i / DIM] + i % DIM];
    for (int i = t; i < NQ * NL * 3; i += nt) {
        const int q = i / (3 * NL), a = (i / 3) % NL, J = i % 3;
#if DIM == 3
        const double* g = POINT_TABLE(e, q) + 3 * a;
        G[i] = g[0] * inverse[e * 9 + J] + g[1] * inverse[e * 9 + 3 + J] + g[2] * inverse[e * 9 + 6 + J];
#elif HOOP
        G[i] = (J < 2) ? POINT_TABLE(e, q)[2 * a + J] : hoop[(e * NQ + q) * NL + a];
#else
        G[i] = (J < 2) ? POINT_TABLE(e, q)[2 * a + J] : 0.0;
#endif
    }
    __syncthreads();
    for (int q = t; q < NQ; q += nt) {
        double F[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        for (int a = 0; a < NL; ++a) {
            const double* g = G + (q * NL + a) * 3;
            for (int i = 0; i < DIM; ++i)
                for (int J = 0; J < DIM; ++J) F[3 * i + J] += U[a * DIM + i] * g[J];
#if HOOP
            F[8] += U[a * DIM] * g[2];
#endif
        }
        double next[NS];   // the trial state is the force kernel's
        Point p;
        material_point(F, moduli[2 * e], moduli[2 * e + 1], c0, c1, c2, dt, committed + (e * NQ + q) * NS, next, &p,
                       true);
        points[q] = p;
    }
    __syncthreads();
    for (int i = t; i < NQ * NR * NR; i += nt) {
        const int q = i / (NR * NR), r = (i / NR) % NR, s = i % NR;
        A[i] = scale * weights[e * NQ + q] * tangent_entry(points[q], ROW_I[r], ROW_J[r], ROW_I[s], ROW_J[s]);
    }
    __syncthreads();
    for (int i = t; i < NQ * NR * ND; i += nt) {   // sum over the rows (k, L) acting on dof DIM b + k
        const int q = i / (NR * ND), r = (i / ND) % NR, b = (i % ND) / DIM, k = (i % ND) % DIM;
        const double* row = A + (q * NR + r) * NR;
        const double* g = G + (q * NL + b) * 3;
        double value = 0.0;
        for (int L = 0; L < DIM; ++L) value += row[DIM * k + L] * g[L];
#if HOOP
        if (k == 0) value += row[4] * g[2];
#endif
        AG[i] = value;
    }
    __syncthreads();
    double* out = blocks + e * (ND * ND);
    for (int n = t; n < ND * (ND + 1) / 2; n += nt) {   // lower-triangle entry n = r (r + 1) / 2 + s, s <= r
        int r = (int)((sqrt(8.0 * n + 1.0) - 1.0) * 0.5);
        while (r * (r + 1) / 2 > n) --r;
        while ((r + 1) * (r + 2) / 2 <= n) ++r;
        const int s = n - r * (r + 1) / 2, a = r / DIM, i = r % DIM;
        double value = 0.0;
        for (int q = 0; q < NQ; ++q) {
            const double* g = G + (q * NL + a) * 3;
            for (int J = 0; J < DIM; ++J) value += g[J] * AG[(q * NR + DIM * i + J) * ND + s];
#if HOOP
            if (i == 0) value += g[2] * AG[(q * NR + 4) * ND + s];
#endif
        }
        out[r * ND + s] = value;
        out[s * ND + r] = value;
    }
}
"""

_KERNELS = {}   # (dimension, n_local, points, hoop, model) -> (force, tangent) cupy RawKernels, compiled on first use


def _kernels(dimension, n_local, points, hoop, model) -> tuple:
    key = (int(dimension), int(n_local), int(points), bool(hoop), model)
    if key not in _KERNELS:
        from ...core.backend import cp
        defines = {'DIM': key[0], 'NL': key[1], 'NQ': key[2], 'HOOP': int(key[3]), 'MODEL': _MODEL_CODES[model],
                   'NH': _HISTORY_SIZES[model]}
        source = (''.join(f'#define {name} {value}\n' for name, value in defines.items())
                  + _SOURCE.replace('__CREEP_MAX_ITERATIONS__', str(constitutive.CREEP_MAX_ITERATIONS))
                  .replace('__CREEP_TOLERANCE__', repr(float(constitutive.CREEP_TOLERANCE))))
        _KERNELS[key] = (cp.RawKernel(source, 'finite_strain_force'), cp.RawKernel(source, 'finite_strain_tangent'))
    return _KERNELS[key]


class _DevicePart:
    """Device arrays, sizes and kernels of one fem KernelPart."""

    def __init__(self, part, model, parameters):
        from ...core.backend import cp
        self.elements, self.n_local = part.dofs.shape
        self.points = part.weights.shape[1]
        self.dimension = part.table.shape[-1]
        self.offset, self.chunks = int(part.offset), part.chunks
        self.columns = self.dimension * self.n_local
        self.force_kernel, self.tangent_kernel = _kernels(self.dimension, self.n_local, self.points,
                                                          part.hoop is not None, model)
        # E and nu are per mesh element: the first point of each element carries them
        first_points = self.offset + self.points * np.arange(self.elements)
        bulk, shear = constitutive.lame(np.asarray(parameters.youngs_modulus)[first_points],
                                        np.asarray(parameters.poisson_ratio)[first_points])

        def upload(values):
            return cp.asarray(np.ascontiguousarray(values, dtype=np.float64))
        self.dofs = cp.asarray(part.dofs)
        self.table = upload(part.table)
        self.shared_table = part.inverse is not None    # one reference table for every element
        self.inverse = None if part.inverse is None else upload(part.inverse)
        self.weights = upload(part.weights)
        self.hoop = None if part.hoop is None else upload(part.hoop)
        self.moduli = upload(np.stack([bulk, shear], axis=1))

    def arrays(self, first, last, dummy) -> tuple:
        """The leading kernel arguments of elements first .. last - 1 (dummy: the unused inverse / hoop)."""
        rows = slice(first, last)
        return (self.dofs[rows], self.table if self.shared_table else self.table[rows],
                dummy if self.inverse is None else self.inverse[rows], self.weights[rows],
                dummy if self.hoop is None else self.hoop[rows], self.moduli[rows])

    def states(self, first, last) -> slice:
        """The point rows of elements first .. last - 1 in a state array."""
        return slice(self.offset + first * self.points, self.offset + last * self.points)

    @property
    def device_bytes(self) -> int:
        return int(sum(array.nbytes for array in (self.dofs, self.table, self.inverse, self.weights, self.hoop,
                                                  self.moduli) if array is not None))


class FiniteStrainKernels:
    """Device evaluation of one material model on the points of a FiniteStrainAssembler[3D]: `force` (the trial state of
    a displacement), `tangent_data` at that displacement, `commit` (the trial state becomes the committed one: a failed
    increment never calls it), `point_state` (host copies). parameters: constitutive.Parameters (E, nu per point, the
    model's constants as numbers); the history starts at rest. The assembler's pattern must not change afterwards."""

    def __init__(self, assembler, model, parameters):
        from ...core.backend import cp
        if model not in _MODEL_CODES:
            raise ValueError(f"FiniteStrainKernels: no kernel for {model!r} (have: {', '.join(KERNEL_MODELS)})")
        self.model = model
        self.n_vector, self.n_points, self.n_groups = assembler.n_vector, assembler.n_points, assembler.n_groups
        constants = [np.float64(getattr(parameters, name)) for name in _CONSTANTS[model]]
        self._constants = tuple(constants + [np.float64(0.0)] * (3 - len(constants)))
        self._parts = [_DevicePart(part, model, parameters) for part in assembler.kernel_parts()]
        self.pattern = assembler.pattern.to_device()
        self._dummy = cp.zeros(1)
        self._displacement = cp.zeros(self.n_vector)
        self._force = cp.zeros(self.n_vector + FLAGS)
        size = state_size(model)
        self._committed, self._trial = cp.zeros((self.n_points, size)), cp.zeros((self.n_points, size))
        self._data = self.pattern.zeros()
        self._blocks = cp.empty(max((last - first) * part.columns ** 2 for part in self._parts
                                    for first, last, _ in part.chunks))
        self._time_step = None        # history time step [s] of the evaluated trial state, None: no trial state
        self._mass = self._damping = None   # pattern data of the dynamic matrices

    @property
    def device_bytes(self) -> int:
        """Pool bytes of the kept arrays."""
        kept = (self._displacement, self._force, self._committed, self._trial, self._data, self._blocks, self._mass,
                self._damping)
        return (self.pattern.device_bytes + sum(part.device_bytes for part in self._parts)
                + int(sum(array.nbytes for array in kept if array is not None)))

    def force(self, displacement, time_step) -> np.ndarray:
        """Host (n_vector,) int G^T P dV of a flat host displacement, its trial state kept on the device (history over
        time_step [s]). FloatingPointError as constitutive.evaluate: an inverted element, an unconverged creep
        return. One upload and one download (force and failure counts together)."""
        from ...core.backend import cp
        self._time_step = None
        self._displacement.set(np.ascontiguousarray(displacement, dtype=np.float64))
        self._force.fill(0.0)
        time_step = np.float64(time_step)
        for part in self._parts:
            rows = part.states(0, part.elements)
            part.force_kernel((-(-part.elements // FORCE_THREADS),), (FORCE_THREADS,), (
                *part.arrays(0, part.elements, self._dummy), self._displacement, self._committed[rows],
                self._trial[rows], self._force, *self._constants, time_step, np.int64(self.n_vector),
                np.int32(part.elements)))
        values = cp.asnumpy(self._force)
        inverted, unconverged = values[self.n_vector:]
        if inverted:
            raise FloatingPointError(constitutive.inverted_message(self.model))
        if unconverged:
            raise FloatingPointError(constitutive.creep_message(self.model))
        self._time_step = time_step
        return values[:self.n_vector]

    def tangent_data(self, scale=1.0, base=None):
        """Device pattern data (nnz,) of base (device data or None) + scale x int G^T A G dV at the displacement of the
        last `force` call (the buffer of this object: valid until the next call)."""
        from ...core.backend import cp
        if self._time_step is None:
            raise RuntimeError('FiniteStrainKernels.tangent_data: no evaluated displacement (force first)')
        if base is None:
            self._data.fill(0.0)
        else:
            cp.copyto(self._data, base)
        for part in self._parts:
            width = part.columns
            for first, last, group in part.chunks:
                count = last - first
                blocks = self._blocks[:count * width * width].reshape(count, width, width)
                part.tangent_kernel((count,), (_tangent_threads(width),), (
                    *part.arrays(first, last, self._dummy), self._displacement,
                    self._committed[part.states(first, last)], blocks, *self._constants, self._time_step,
                    np.float64(scale), np.int32(count)))
                self.pattern.add(self._data, group, blocks)
        return self._data

    def add_blocks(self, data, extra_index, blocks, members=None) -> None:
        """Assembler.add_blocks on the device: host blocks of every member of extra group `extra_index` uploaded and
        summed into `data` (a member subset has no device scatter: NotImplementedError)."""
        from ...core.backend import cp
        if members is not None:
            raise NotImplementedError("FiniteStrainKernels.add_blocks: a member subset's blocks stay on the host route")
        self.pattern.add(data, self.n_groups + int(extra_index),
                         cp.asarray(np.ascontiguousarray(blocks, dtype=np.float64)))

    def reduced_values(self, data):
        """Device values of the free rows / columns of `data` in the host pattern's reduced order (a new array)."""
        return self.pattern.reduced_values(data)

    def commit(self) -> None:
        """The trial state of the last `force` call becomes the committed state."""
        if self._time_step is None:
            raise RuntimeError('FiniteStrainKernels.commit: no evaluated trial state')
        self._committed, self._trial = self._trial, self._committed
        self._time_step = None

    def point_state(self) -> tuple:
        """Host copies (history as constitutive.initial_history's keys and shapes, Cauchy stress (n_points, 3, 3)) of
        the committed state (one download)."""
        from ...core.backend import cp
        state = cp.asnumpy(self._committed)

        def tensor(first):
            return state[:, first + _FULL_OF_SYMMETRIC].reshape(-1, 3, 3)
        history = {}
        if self.model == 'j2_plasticity':
            history = {'plastic_strain': tensor(0), 'equivalent_plastic_strain': state[:, 6].copy(),
                       'back_stress': tensor(7)}
        elif self.model in constitutive.CREEP:
            history = {'creep_strain': tensor(0), 'equivalent_creep_strain': state[:, 6].copy()}
        return history, tensor(_HISTORY_SIZES[self.model])

    # ---- dynamics ----
    def set_dynamic_matrices(self, mass, damping=None) -> None:
        """Upload the constant pattern data of the mass and damping matrices (host (nnz,))."""
        from ...core.backend import cp
        self._mass = cp.asarray(mass)
        self._damping = None if damping is None else cp.asarray(damping)

    def dynamic_data(self, mass_scale, damping_scale):
        """New device data mass_scale M + damping_scale C (the base of an increment's tangents)."""
        data = float(mass_scale) * self._mass
        if self._damping is not None:
            data += float(damping_scale) * self._damping
        return data
