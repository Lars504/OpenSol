"""Device (cupy float64) assembly of the coupled drift-diffusion Newton system: carrier statistics, face terms, continuity
rows with their CSR values and the damped state update as CUDA kernels on the flat face lists (DeviceAssembly), and the
evaluator DriftDiffusionCore._newton runs on them (DeviceNewtonWork). gpu only, float64 only: the host route
(DriftDiffusionCore._coupled_system) is the reference and serves everything device_newton_refusal names."""
# Per assembly: carrier_statistics (sites; Fermi-Dirac / incomplete ionisation only) -> face_terms (faces: the three
# fluxes and their derivatives, each computed once) -> carrier_rows (sites: every row gathers its faces in the order the
# host bincount adds them, the faces it is the lower site of first, so the sums are deterministic: no atomics on a value)
# -> newton_update (sites). The formulas are those of _coupled_system, _recombination, carrier_storage,
# carrier_models.CarrierStatistics.terms and fermi_dirac: a change there changes its kernel in the same edit
# (selftests_statistics._check_jacobian compares both). carrier_rows writes the CSR values of _PinnedPattern
# (_COUPLED_LAYOUT) straight to their slots and equilibrates each row, so nothing passes through COO values.
#
# Host reads (status, 40 bytes): a full Newton step reads it before the factorisation (NaN / inf is never factorised) and
# after the update, a chord step after the update only.
import math
from typing import NamedTuple

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from . import fermi_dirac
from .carrier_models import _EXP_LIMIT

_BLOCK = 128          # threads per block of every kernel
_NEIGHBOUR_WIDTH = (1, 2, 2)   # column components of a face neighbour per row component (u: u; n: u, n; p: u, p)
_OWN_WIDTH = 3        # column components of the own site in every row
# CSR entries: 2 x sum(_NEIGHBOUR_WIDTH) per face, 3 x _OWN_WIDTH per site (pinned rows hold fewer)
_ENTRIES_PER_FACE, _ENTRIES_PER_SITE = 2 * sum(_NEIGHBOUR_WIDTH), 3 * _OWN_WIDTH
# status words (uint64): bits of the largest update (a non-negative double: ordered as its bits), then flags
_ERROR, _BAD_SYSTEM, _BAD_INVERSE, _BAD_DELTA, _BAD_CARRIERS = range(5)
_STATUS_WORDS = 5


class NewtonUpdate(NamedTuple):
    """Outcome of applying a Newton solution to a candidate state: whether the solution was finite, the largest update
    (max |du|, |dn| / (n + floor)) and whether the updated carriers are finite."""
    delta_finite: bool
    error: float
    carriers_finite: bool


def unsupported_terms(core) -> tuple:
    """Names of the active terms of a DriftDiffusionCore the kernels do not evaluate (each adds blocks to
    core.newton_layout, overrides face fluxes or adds lagged sources); () = the kernels give its whole Newton system."""
    terms = (('impact ionisation', core._impact), ('band-to-band tunnelling', core._tunneling),
             ('trap-assisted tunnelling', core._trap_tunneling),
             ('element-based field generation', core._element_field),
             ('thermionic or Schottky faces', core._thermionic),
             ('non-local tunnelling sources', core._lagged_sources))
    return tuple(name for name, data in terms if data is not None)


def device_newton_refusal(core) -> str:
    """Why core assembles its coupled Newton systems on the host, '' when the kernels do it: they need the gpu backend, a
    cuDSS 'linear' back end (the only one that factorises device values), a system without unsupported_terms, at least
    one face and int32 CSR indices. The one place that decides the route."""
    if core.host_newton:
        return 'host assembly forced (host_newton)'
    solver = core.linear_solver
    if solver.backend != 'gpu':
        return f'the linear solver runs on the {solver.backend} backend'
    if solver.back_end not in CUDSS_BACK_ENDS:
        return f"the linear back end '{solver.back_end}' takes host matrices"
    terms = unsupported_terms(core)
    if terms:
        return f"terms without a kernel: {', '.join(terms)}"
    faces = int(core.face_lo.size)
    if faces == 0:
        return 'a single control volume (no face)'
    if _ENTRIES_PER_FACE * faces + _ENTRIES_PER_SITE * int(core.n_cells) >= 2 ** 31:
        return 'more than 2^31 matrix entries'
    return ''


# ---- kernels ----
def _constant_array(name, values):
    """CUDA constant double array of `values` (repr: exact round trip)."""
    body = ', '.join(repr(float(value)) for value in values)
    return f'__constant__ double {name}[{len(values)}] = {{{body}}};\n'


def _statistics_constants():
    """Constants of the F_1/2 representation and its inverse (fermi_dirac), written into the kernel source."""
    series = [(-1.0) ** (k + 1) / k ** 1.5 for k in range(2, fermi_dirac._SERIES_TERMS + 1)]
    defines = {
        'TABLE_LOW': fermi_dirac._TABLE_LOW, 'TABLE_HIGH': fermi_dirac._TABLE_HIGH,
        'STEPS_PER_UNIT': float(fermi_dirac._STEPS_PER_UNIT),
        'LOG_PREFACTOR': fermi_dirac._ASYMPTOTIC_LOG_PREFACTOR,
        'JOYCE_DIXON_LIMIT': fermi_dirac._JOYCE_DIXON_LIMIT,
        'DEGENERATE_FACTOR': 0.75 * fermi_dirac._SQRT_PI,
        'INVERSE_TOLERANCE': fermi_dirac._INVERSE_TOLERANCE,
        'INVERSE_ROUNDOFF': fermi_dirac._INVERSE_ROUNDOFF_ULPS * float(np.finfo(np.float64).eps),
        'EXP_LIMIT': float(_EXP_LIMIT),
    }
    text = ''.join(f'#define {name} ({float(value)!r})\n' for name, value in defines.items())
    counts = {'TABLE_NODES': fermi_dirac._TABLE_G.size, 'SERIES_COUNT': len(series),
              'ASYMPTOTIC_COUNT': len(fermi_dirac._ASYMPTOTIC), 'JOYCE_DIXON_COUNT': len(fermi_dirac._JOYCE_DIXON),
              'INVERSE_ITERATIONS': fermi_dirac._INVERSE_ITERATIONS}
    text += ''.join(f'#define {name} {int(value)}\n' for name, value in counts.items())
    return (text + _constant_array('SERIES', series) + _constant_array('ASYMPTOTIC', fermi_dirac._ASYMPTOTIC)
            + _constant_array('JOYCE_DIXON', fermi_dirac._JOYCE_DIXON))


# degeneracy (N, 4): g_n, g_p, d g_n / dn, d g_p / dp; ionized (N, 4): N_D+, N_A-, d N_D+ / dn, d N_A- / dp (scaled, 0 off
# the semiconductor); FERMI: Fermi-Dirac (else Boltzmann: eta = ln(density / N)), IONIZATION: incomplete ionisation
_STATISTICS_SOURCE = r"""
// (g, dg / d eta) of g = ln F_1/2(eta) - eta: series, cubic Hermite table, Sommerfeld series (fermi_dirac)
__device__ __forceinline__ void degeneracy_log(const double eta, const double* table_g, const double* table_slope,
                                               double* g, double* slope)
{
    if (eta <= TABLE_LOW) {
        const double z = exp(eta);
        double power = 1.0, total = 0.0, derivative = 0.0;
        for (int k = 0; k < SERIES_COUNT; ++k) {
            power *= z;
            const double term = SERIES[k] * power;
            total += term;
            derivative += (k + 1) * term;
        }
        *g = log1p(total);
        *slope = derivative / (1.0 + total);
    } else if (eta >= TABLE_HIGH) {
        const double inverse_square = 1.0 / (eta * eta);
        double power = 1.0, total = 0.0, derivative = 0.0;
        for (int k = 0; k < ASYMPTOTIC_COUNT; ++k) {
            power *= inverse_square;
            total += ASYMPTOTIC[k] * power;
            derivative -= 2.0 * (k + 1) * ASYMPTOTIC[k] * power / eta;
        }
        *g = LOG_PREFACTOR + 1.5 * log(eta) + log1p(total) - eta;
        *slope = 1.5 / eta + derivative / (1.0 + total) - 1.0;
    } else {
        const double position = (eta - TABLE_LOW) * STEPS_PER_UNIT;
        int index = (int)floor(position);
        if (index < 0) index = 0;
        if (index > TABLE_NODES - 2) index = TABLE_NODES - 2;
        const double s = position - index, s2 = s * s, s3 = s2 * s;
        const double y0 = table_g[index], y1 = table_g[index + 1];
        const double m0 = table_slope[index] / STEPS_PER_UNIT, m1 = table_slope[index + 1] / STEPS_PER_UNIT;
        *g = (2.0 * s3 - 3.0 * s2 + 1.0) * y0 + (s3 - 2.0 * s2 + s) * m0 + (3.0 * s2 - 2.0 * s3) * y1
             + (s3 - s2) * m1;
        *slope = ((6.0 * s2 - 6.0 * s) * y0 + (3.0 * s2 - 4.0 * s + 1.0) * m0 + (6.0 * s - 6.0 * s2) * y1
                  + (3.0 * s2 - 2.0 * s) * m1) * STEPS_PER_UNIT;
    }
}

// eta with ln F_1/2(eta) = log_value: Newton per site to the host's update limit; false when it does not get there
__device__ __forceinline__ bool inverse_fermi_half(const double log_value, const double* table_g,
                                                   const double* table_slope, double* eta_out)
{
    const double value = exp(fmin(log_value, EXP_LIMIT));
    double eta;
    if (value <= JOYCE_DIXON_LIMIT) {
        double power = 1.0, correction = 0.0;
        for (int k = 0; k < JOYCE_DIXON_COUNT; ++k) {
            power *= value;
            correction += JOYCE_DIXON[k] * power;
        }
        eta = log_value + correction;
    } else {
        eta = pow(DEGENERATE_FACTOR * value, 2.0 / 3.0);
    }
    for (int iteration = 0; iteration < INVERSE_ITERATIONS; ++iteration) {
        double g, slope;
        degeneracy_log(eta, table_g, table_slope, &g, &slope);
        const double update = (eta + g - log_value) / (1.0 + slope);
        const double limit = fmax(INVERSE_TOLERANCE,
                                  INVERSE_ROUNDOFF * (fabs(eta) + fabs(g) + fabs(log_value)) / (1.0 + slope));
        eta -= update;
        if (fabs(update) <= limit) {
            *eta_out = eta;
            return true;
        }
    }
    *eta_out = eta;
    return false;
}

// ln(1 + e^z), overflow-free
__device__ __forceinline__ double log_one_plus_exp(const double z)
{
    return z > 0.0 ? z + log1p(exp(-z)) : log1p(exp(z));
}

// one carrier of one semiconductor site: (g, dg / d density) and (ionised dopants, their density derivative)
__device__ __forceinline__ bool carrier_terms(const double density, const double log_dos, const double level,
                                              const double dopants, const double* table_g, const double* table_slope,
                                              double* g, double* lam, double* charge, double* charge_slope)
{
    const bool positive = density > 0.0;
    const double log_value = (positive ? log(density) : log_dos) - log_dos;
    const double safe = positive ? density : 1.0;
    double eta = log_value, ratio = 1.0;
    bool converged = true;
#if FERMI
    double slope;
    converged = inverse_fermi_half(log_value, table_g, table_slope, &eta);
    degeneracy_log(eta, table_g, table_slope, g, &slope);
    ratio = 1.0 + slope;
    *lam = slope / (ratio * safe);
#endif
#if IONIZATION
    const double z = fmin(level + eta, EXP_LIMIT);
    const double share = exp(-log_one_plus_exp(z));
    *charge = dopants * share;
    *charge_slope = -dopants * (share * exp(-log_one_plus_exp(-z))) / (ratio * safe);
#endif
    return converged;
}

extern "C" __global__
void carrier_statistics(const double* __restrict__ state, const bool* __restrict__ semiconductor,
                        const double* __restrict__ log_dos, const double* __restrict__ levels,
                        const double* __restrict__ dopants, const double* __restrict__ table_g,
                        const double* __restrict__ table_slope, double* __restrict__ degeneracy,
                        double* __restrict__ ionized, unsigned long long* __restrict__ status, const int n_sites)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_sites) return;
    double g[2] = {0.0, 0.0}, lam[2] = {0.0, 0.0}, charge[2] = {0.0, 0.0}, charge_slope[2] = {0.0, 0.0};
    if (semiconductor[s]) {
        bool converged = true;
        for (int carrier = 0; carrier < 2; ++carrier) {
#if IONIZATION
            const double level = levels[2 * s + carrier], dopant = dopants[2 * s + carrier];
#else
            const double level = 0.0, dopant = 0.0;
#endif
            converged = carrier_terms(state[3 * s + 1 + carrier], log_dos[2 * s + carrier], level, dopant, table_g,
                                      table_slope, &g[carrier], &lam[carrier], &charge[carrier],
                                      &charge_slope[carrier]) && converged;
        }
        if (!converged) atomicOr(status + BAD_INVERSE, 1ULL);
    }
    for (int carrier = 0; carrier < 2; ++carrier) {
#if FERMI
        degeneracy[4 * s + carrier] = g[carrier];
        degeneracy[4 * s + 2 + carrier] = lam[carrier];
#endif
#if IONIZATION
        ionized[4 * s + carrier] = charge[carrier];
        ionized[4 * s + 2 + carrier] = charge_slope[carrier];
#endif
    }
}
"""

# fluxes (F, 3): S_u = g (u_lo - u_hi), S_n = c_n (n_lo B(-d_n) - n_hi B(d_n)), S_p = c_p (p_lo B(d_p) - p_hi B(-d_p));
# slopes (F, 6), JACOBIAN: dS_n / d(n_lo, n_hi, u_hi), dS_p / d(p_lo, p_hi, u_hi). OFFSETS: band offsets (F, 2);
# FERMI: the degeneracy logs join d; SATURATION (F, 4): x / |du| slope (0: none) and beta of electrons, then holes.
# B(d) and B(-d) are each evaluated, never B(d) + d (cancels at large -d).
_FACE_SOURCE = r"""
#define SPLIT (OFFSETS || FERMI)

__device__ __forceinline__ double bernoulli(const double x)
{
    return fabs(x) < SERIES_LIMIT ? 1.0 - 0.5 * x + x * x / 12.0 : x / expm1(x);
}

// dB / dx at x with b = B(x)
__device__ __forceinline__ double bernoulli_slope(const double x, const double b)
{
    return fabs(x) < SERIES_LIMIT ? -0.5 + x / 6.0 : b * (1.0 - b - x) / x;
}

// Caughey-Thomas high-field factor on the coefficient c and dc / du_hi
__device__ __forceinline__ void saturate_coefficient(const double du, const double slope, const double beta, double* c,
                                                     double* dc)
{
    *dc = 0.0;
    if (!(slope > 0.0)) return;
    const double x = slope * fabs(du), base = *c;
    const double power = pow(x, beta), sum = 1.0 + power;
    const double phi = pow(sum, -1.0 / beta);
    *c = base * phi;
    if (x > 0.0) *dc = base * (-(power / x) * phi / sum) * slope * (du > 0.0 ? 1.0 : -1.0);
}

extern "C" __global__
void face_terms(const double* __restrict__ state, const int* __restrict__ face_lo, const int* __restrict__ face_hi,
                const double* __restrict__ conductance, const double* __restrict__ carrier_n,
                const double* __restrict__ carrier_p, const double* __restrict__ offsets,
                const double* __restrict__ saturation, const double* __restrict__ degeneracy,
                double* __restrict__ fluxes, double* __restrict__ slopes, const double thermal_voltage,
                const double charge_scale, const int n_faces)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= n_faces) return;
    const int lo = face_lo[f], hi = face_hi[f];
    const double u_lo = state[3 * lo], n_lo = state[3 * lo + 1], p_lo = state[3 * lo + 2];
    const double u_hi = state[3 * hi], n_hi = state[3 * hi + 1], p_hi = state[3 * hi + 2];
    const double du = u_hi - u_lo;
    double d_n = du;
#if SPLIT
    double d_p = du;
#endif
#if OFFSETS
    d_n += offsets[2 * f];
    d_p -= offsets[2 * f + 1];
#endif
#if FERMI
    d_n += degeneracy[4 * hi] - degeneracy[4 * lo];
    d_p -= degeneracy[4 * hi + 1] - degeneracy[4 * lo + 1];
#endif
    const double bn_plus = bernoulli(d_n), bn_minus = bernoulli(-d_n);
#if SPLIT
    const double bp_plus = bernoulli(d_p), bp_minus = bernoulli(-d_p);
#else
    const double bp_plus = bn_plus, bp_minus = bn_minus;
#endif
    double c_n = carrier_n[f], c_p = carrier_p[f];
#if SATURATION
    double dc_n, dc_p;
    saturate_coefficient(du, saturation[4 * f], saturation[4 * f + 1], &c_n, &dc_n);
    saturate_coefficient(du, saturation[4 * f + 2], saturation[4 * f + 3], &c_p, &dc_p);
#endif
    const double shape_n = n_lo * bn_minus - n_hi * bn_plus;
    const double shape_p = p_lo * bp_plus - p_hi * bp_minus;
    fluxes[3 * f] = conductance[f] * thermal_voltage / charge_scale * (u_lo - u_hi);
    fluxes[3 * f + 1] = c_n * shape_n;
    fluxes[3 * f + 2] = c_p * shape_p;
#if JACOBIAN
    const double sn_plus = bernoulli_slope(d_n, bn_plus), sn_minus = bernoulli_slope(-d_n, bn_minus);
#if SPLIT
    const double sp_plus = bernoulli_slope(d_p, bp_plus), sp_minus = bernoulli_slope(-d_p, bp_minus);
#else
    const double sp_plus = sn_plus, sp_minus = sn_minus;
#endif
    const double k_n = c_n * (n_lo * sn_minus + n_hi * sn_plus);
    const double k_p = c_p * (p_lo * sp_plus + p_hi * sp_minus);
    double n_lower = c_n * bn_minus, n_upper = -c_n * bn_plus, n_slope = -k_n;
    double p_lower = c_p * bp_plus, p_upper = -c_p * bp_minus, p_slope = k_p;
#if SATURATION
    n_slope += shape_n * dc_n;
    p_slope += shape_p * dc_p;
#endif
#if FERMI
    n_lower += k_n * degeneracy[4 * lo + 2];
    n_upper -= k_n * degeneracy[4 * hi + 2];
    p_lower += k_p * degeneracy[4 * lo + 3];
    p_upper -= k_p * degeneracy[4 * hi + 3];
#endif
    slopes[6 * f] = n_lower;
    slopes[6 * f + 1] = n_upper;
    slopes[6 * f + 2] = n_slope;
    slopes[6 * f + 3] = p_lower;
    slopes[6 * f + 4] = p_upper;
    slopes[6 * f + 5] = p_slope;
#endif
}
"""

# Rows of site s. Incidence: site_faces[site_start[s] : site_split[s]] = the faces s is the lower site of, up to
# site_start[s + 1] those it is the upper site of; site_positions = the column rank of the neighbour in the scalar row of
# s, diagonal[s] = that of s itself (_SiteGraph), so the slot of a neighbour in row a is row start + rank x width_a, + 3 -
# width_a behind the own site's three columns (_PinnedPattern). rhs = -residual / row_norm (0 on held rows). JACOBIAN:
# values = the L1-equilibrated CSR data and row_norm are written (held rows: a unit diagonal), else row_norm is that of
# the last factorised Jacobian (a chord step). TIME: + time_coefficient S(x) + history on the carrier rows.
_ROW_SOURCE = r"""
extern "C" __global__
void carrier_rows(const double* __restrict__ state, const double* __restrict__ generation,
                  const double* __restrict__ history, const double* __restrict__ fluxes,
                  const double* __restrict__ slopes, const double* __restrict__ degeneracy,
                  const double* __restrict__ ionized, const double* __restrict__ conductance,
                  const int* __restrict__ site_start, const int* __restrict__ site_split,
                  const int* __restrict__ site_faces, const int* __restrict__ site_positions,
                  const int* __restrict__ diagonal, const int* __restrict__ row_start,
                  const double* __restrict__ cell_area, const double* __restrict__ charge_fraction,
                  const double* __restrict__ doping, const double* __restrict__ n_intrinsic,
                  const double* __restrict__ lifetime_n, const double* __restrict__ lifetime_p,
                  const double* __restrict__ radiative, const double* __restrict__ auger_n,
                  const double* __restrict__ auger_p, const bool* __restrict__ semiconductor,
                  const bool* __restrict__ pinned, double* __restrict__ values, double* __restrict__ row_norm,
                  double* __restrict__ rhs, unsigned long long* __restrict__ status, const double density_scale,
                  const double thermal_voltage, const double charge_scale, const double time_coefficient,
                  const int n_sites)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_sites) return;
    const double n = state[3 * s + 1], p = state[3 * s + 2];
    const double area = cell_area[s], fraction = charge_fraction[s];
    const int begin = site_start[s], split = site_split[s], end = site_start[s + 1];

    // sums over the faces s is the lower / upper site of (their difference: the row's face term)
    double lower_u = 0.0, lower_n = 0.0, lower_p = 0.0, upper_u = 0.0, upper_n = 0.0, upper_p = 0.0;
#if JACOBIAN
    const int start_u = row_start[3 * s], start_n = row_start[3 * s + 1], start_p = row_start[3 * s + 2];
    const bool free_u = !pinned[3 * s], free_n = !pinned[3 * s + 1], free_p = !pinned[3 * s + 2];
    const int rank = diagonal[s];
    double own_uu = 0.0, own_nu = 0.0, own_nn = 0.0, own_pu = 0.0, own_pp = 0.0;
#endif
    for (int entry = begin; entry < end; ++entry) {
        const int f = site_faces[entry];
        const bool is_lower = entry < split;
        if (is_lower) {
            lower_u += fluxes[3 * f];
            lower_n += fluxes[3 * f + 1];
            lower_p += fluxes[3 * f + 2];
        } else {
            upper_u += fluxes[3 * f];
            upper_n += fluxes[3 * f + 1];
            upper_p += fluxes[3 * f + 2];
        }
#if JACOBIAN
        const double g = conductance[f] * thermal_voltage / charge_scale / area;
        const double* d = slopes + 6 * f;
        const int position = site_positions[entry];
        const int behind = position > rank ? 1 : 0;
        // own columns: + S on the lower site's row, - S on the upper one's
        own_uu += g;
        own_nu -= d[2];
        own_pu -= d[5];
        own_nn += is_lower ? d[0] : -d[1];
        own_pp += is_lower ? d[3] : -d[4];
        if (free_u) values[start_u + position + 2 * behind] = -g;
        if (free_n) {
            const int slot = start_n + 2 * position + behind;
            values[slot] = d[2];
            values[slot + 1] = is_lower ? d[1] : -d[0];
        }
        if (free_p) {
            const int slot = start_p + 2 * position + behind;
            values[slot] = d[5];
            values[slot + 1] = is_lower ? d[4] : -d[3];
        }
#endif
    }

    // recombination: SRH (mid-gap trap) + radiative + Auger, physical densities
    const double electrons = n * density_scale, holes = p * density_scale, n_i = n_intrinsic[s];
#if FERMI
    const double equilibrium = n_i * n_i * exp(degeneracy[4 * s] + degeneracy[4 * s + 1]);
#else
    const double equilibrium = n_i * n_i;
#endif
    const double excess = electrons * holes - equilibrium;
    const double tau_n = lifetime_n[s], tau_p = lifetime_p[s];
    const double denominator = semiconductor[s] ? tau_p * (electrons + n_i) + tau_n * (holes + n_i) : 1.0;
    const double rate = 1.0 / denominator + radiative[s] + (auger_n[s] * electrons + auger_p[s] * holes);
    const double source = area * (fraction * excess * rate / density_scale - generation[s]);
#if IONIZATION
    const double donors = ionized[4 * s], acceptors = ionized[4 * s + 1];
    const double charge = p - n + donors - acceptors;
#else
    const double charge = p - n + doping[s] / density_scale;
#endif
    double residual[3];
    residual[0] = (lower_u - upper_u) / area - fraction * charge;
    residual[1] = lower_n - upper_n + source;
    residual[2] = lower_p - upper_p + source;
#if TIME
    const double volume = area * fraction;
#if IONIZATION
    residual[1] += time_coefficient * (volume * (n - donors)) + history[2 * s];
    residual[2] += time_coefficient * (volume * (p - acceptors)) + history[2 * s + 1];
#else
    residual[1] += time_coefficient * (volume * n) + history[2 * s];
    residual[2] += time_coefficient * (volume * p) + history[2 * s + 1];
#endif
#endif
    bool finite = isfinite(residual[0]) && isfinite(residual[1]) && isfinite(residual[2]);

#if JACOBIAN
    double dexcess_dn = holes, dexcess_dp = electrons;
#if FERMI
    dexcess_dn -= equilibrium * degeneracy[4 * s + 2] / density_scale;
    dexcess_dp -= equilibrium * degeneracy[4 * s + 3] / density_scale;
#endif
    const double square = denominator * denominator;
    const double dr_dn = area * (fraction * (dexcess_dn * rate - excess * tau_p / square + excess * auger_n[s]));
    const double dr_dp = area * (fraction * (dexcess_dp * rate - excess * tau_n / square + excess * auger_p[s]));
#if IONIZATION
    const double free_share_n = 1.0 - ionized[4 * s + 2], free_share_p = 1.0 - ionized[4 * s + 3];
#else
    const double free_share_n = 1.0, free_share_p = 1.0;
#endif
    double site_n = dr_dn, site_p = dr_dp;
#if TIME
    site_n += time_coefficient * (volume * free_share_n);
    site_p += time_coefficient * (volume * free_share_p);
#endif
    own_nn += site_n;
    own_pp += site_p;
    if (free_u) {
        const int slot = start_u + rank;
        values[slot] = own_uu;
        values[slot + 1] = fraction * free_share_n;
        values[slot + 2] = -fraction * free_share_p;
    }
    if (free_n) {
        const int slot = start_n + 2 * rank;
        values[slot] = own_nu;
        values[slot + 1] = own_nn;
        values[slot + 2] = dr_dp;
    }
    if (free_p) {
        const int slot = start_p + 2 * rank;
        values[slot] = own_pu;
        values[slot + 1] = dr_dn;
        values[slot + 2] = own_pp;
    }
#endif
    for (int component = 0; component < 3; ++component) {
        const int row = 3 * s + component;
        const bool held = pinned[row];
#if JACOBIAN
        const int first = row_start[row], last = row_start[row + 1];
        double norm = 1.0;
        if (held) {
            values[first] = 1.0;
        } else {
            norm = 0.0;
            for (int slot = first; slot < last; ++slot) norm += fabs(values[slot]);
            finite = finite && isfinite(norm);
            if (!(norm > 0.0)) norm = 1.0;
            for (int slot = first; slot < last; ++slot) values[slot] /= norm;
        }
        row_norm[row] = norm;
#else
        const double norm = row_norm[row];
#endif
        rhs[row] = held ? 0.0 : -residual[component] / norm;
    }
    if (!finite) atomicOr(status + BAD_SYSTEM, 1ULL);
}
"""

# candidate = state with the potential update limited to sign(d) ln(1 + |d|), carriers c (1 + r) for r = dc / c >= 0, else c
# e^r, at least CARRIER_FLOOR; held unknowns stay (the state holds their targets). status ERROR: the bits of max |du|,
# |dc| / (c + floor) over the free unknowns
_UPDATE_SOURCE = r"""
extern "C" __global__
void newton_update(const double* __restrict__ state, const double* __restrict__ solution,
                   const double* __restrict__ error_floor, const bool* __restrict__ pinned,
                   double* __restrict__ candidate, unsigned long long* __restrict__ status, const int n_sites)
{
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_sites) return;
    if (!(isfinite(solution[3 * s]) && isfinite(solution[3 * s + 1]) && isfinite(solution[3 * s + 2]))) {
        atomicOr(status + BAD_DELTA, 1ULL);
        return;
    }
    const double u = state[3 * s], du = pinned[3 * s] ? 0.0 : solution[3 * s];
    double error = fabs(du);
    candidate[3 * s] = u + copysign(log1p(fabs(du)), du);
    bool finite = true;
    for (int carrier = 0; carrier < 2; ++carrier) {
        const int row = 3 * s + 1 + carrier;
        const double c = state[row];
        if (pinned[row]) {
            candidate[row] = c;
            continue;
        }
        const double change = solution[row];
        const double reference = c + error_floor[2 * s + carrier];
        error = fmax(error, fabs(change) / (reference > 0.0 ? reference : 1.0));
        const double relative = change / (c > 0.0 ? c : 1.0);
        const double updated = relative >= 0.0 ? c * (1.0 + relative) : c * exp(relative);
        candidate[row] = updated <= CARRIER_FLOOR ? CARRIER_FLOOR : updated;
        finite = finite && isfinite(updated);
    }
    if (!finite) atomicOr(status + BAD_CARRIERS, 1ULL);
    const unsigned long long bits = (unsigned long long)__double_as_longlong(error);
    volatile unsigned long long* largest = status + ERROR;
    if (bits > *largest) atomicMax(status + ERROR, bits);   // the read skips most atomics, the atomic decides
}
"""

_SOURCES = {'face_terms': _FACE_SOURCE, 'carrier_rows': _ROW_SOURCE, 'newton_update': _UPDATE_SOURCE}
_KERNELS = {}   # (kernel name, its compile flags) -> cupy RawKernel, compiled on first use


def _kernel(name, **flags):
    """RawKernel `name` compiled for the #define flags (bool)."""
    key = (name, tuple(sorted(flags.items())))
    kernel = _KERNELS.get(key)
    if kernel is None:
        import cupy as cp

        from .drift_diffusion import _CARRIER_FLOOR, _SERIES_LIMIT
        defines = ''.join(f'#define {flag} {int(value)}\n' for flag, value in flags.items())
        defines += (f'#define ERROR {_ERROR}\n#define BAD_SYSTEM {_BAD_SYSTEM}\n#define BAD_INVERSE {_BAD_INVERSE}\n'
                    f'#define BAD_DELTA {_BAD_DELTA}\n#define BAD_CARRIERS {_BAD_CARRIERS}\n'
                    f'#define SERIES_LIMIT ({_SERIES_LIMIT!r})\n#define CARRIER_FLOOR ({_CARRIER_FLOOR!r})\n')
        source = (_statistics_constants() + _STATISTICS_SOURCE if name == 'carrier_statistics' else _SOURCES[name])
        kernel = _KERNELS[key] = cp.RawKernel(defines + source, name)
    return kernel


# ---- estimates ----
def assembly_bytes(sites, faces, csr_entries, fermi=False, ionization=False, offsets=False, saturation=False) -> int:
    """Device bytes of a DeviceAssembly (its arrays as __init__, refresh and load allocate them)."""
    face_doubles = 3 + 3 + 6 + 2 * offsets + 4 * saturation   # coefficients, fluxes, slopes, offsets, saturation
    # material inputs 9, error floor 2, state and candidate 6, generation 1, history 2, row norm and right-hand side 6;
    # statistics: log N 2, degeneracy 4; levels 2, dopants 2, ionised dopants 4
    site_doubles = 26 + 2 * (fermi or ionization) + 4 * fermi + 8 * ionization
    integers = (2 + 2 * 2) * faces + (3 + 3) * sites   # face sites, incidence (face, rank); starts, split, rank, rows
    return int(8 * (face_doubles * faces + site_doubles * sites + csr_entries) + 4 * integers + 4 * sites)


# float64 operations per face / site, counted from the kernels (a division as 1; _ELEMENTARY per exp / expm1 / log /
# log1p, twice that per pow: approximate library costs)
_ELEMENTARY = 25


def assembly_flops(sites, faces, jacobian=True, fermi=False, ionization=False, offsets=False, saturation=False) -> float:
    """Arithmetic of one assembly (statistics, face_terms, carrier_rows) + newton_update."""
    pairs = 1 + bool(offsets or fermi)   # Bernoulli arguments: one shared by both carriers, or one each
    face = 13 + pairs * 2 * (_ELEMENTARY + 2) + 2 * saturation * (4 * _ELEMENTARY + 10)
    face += 2 * 3   # carrier_rows: three fluxes added on both sites
    site = 36 + fermi * (_ELEMENTARY + 2) + 20 + 3 * _ELEMENTARY   # carrier_rows + newton_update
    if jacobian:
        face += pairs * 2 * 4 + 14 + 4 * saturation + 8 * fermi
        face += 2 * (8 + 2 * sum(_NEIGHBOUR_WIDTH))   # both sites: own sums, neighbour values into norm and division
        site += 26 + 2 * _ENTRIES_PER_SITE
    if fermi:   # per carrier ~4 inverse Newton steps + the final (g, g') at ~70 each, ln, exp and pow
        site += 2 * (4 * _ELEMENTARY + 5 * 70)
    if ionization:
        site += 2 * (4 * _ELEMENTARY + 10)
    return float(faces * face + sites * site)


def assembly_traffic(sites, faces, csr_entries, jacobian=True, fermi=False, ionization=False, offsets=False,
                     saturation=False) -> tuple:
    """(bytes read, bytes written, launches) of one assembly + newton_update: distinct bytes per launch."""
    statistics = bool(fermi or ionization)
    face_read = 8 * (3 + 2 * offsets + 4 * saturation) + 2 * 4            # face_terms: coefficients, sites
    face_read += 8 * 3 + jacobian * 8 * (6 + 1) + 4 * 4                   # carrier_rows: fluxes, slopes, g, incidence
    site_read = 8 * 3 + 32 * fermi                                        # face_terms: state, degeneracy
    site_read += 8 * (3 + 1 + 2 + 9 + 3) + 32 * (fermi + ionization) + 4 * 6 + 4   # carrier_rows
    site_read += 8 * (3 + 3 + 2) + 3                                      # newton_update
    site_read += statistics * (8 * (3 + 2 + 4 * ionization) + 1)          # carrier_statistics
    face_written = 8 * (3 + 6 * jacobian)
    site_written = 8 * (3 + 3 * jacobian) + 8 * 3 + 32 * (fermi + ionization)   # rhs, row norm, candidate, statistics
    # CSR values: written, then summed and divided in place
    return (float(faces * face_read + sites * site_read + jacobian * 8 * csr_entries),
            float(faces * face_written + sites * site_written + jacobian * 2 * 8 * csr_entries), 3 + int(statistics))


# ---- device arrays and launches ----
class DeviceAssembly:
    """Device copies of a DriftDiffusionCore's faces, inputs and Newton work arrays, kept across Newton solves (one per
    core; kernels above). Inputs are matched by the identity of the core's host arrays, which set_inputs and the lagged
    terms rebind and never write in place: a new per-solve input must keep that rule."""

    def __init__(self, core):
        import cupy as cp
        self._cp = cp
        graph = core._site_graph()
        n_sites, n_faces = int(graph.n_sites), int(graph.face_lo.size)
        self.n_sites, self.n_faces = n_sites, n_faces
        lo, hi = graph.face_lo, graph.face_hi
        sides = np.concatenate([lo, hi])
        order = np.argsort(sides, kind='stable')   # per site: faces it is the lower site of, then the upper, ascending
        start = np.concatenate([[0], np.cumsum(np.bincount(sides, minlength=n_sites))])

        def integers(values):
            return cp.asarray(np.ascontiguousarray(values, dtype=np.int32))

        self._face_lo, self._face_hi = integers(lo), integers(hi)
        self._site_start = integers(start)
        self._site_split = integers(start[:-1] + np.bincount(lo, minlength=n_sites))
        self._site_faces = integers(order % n_faces)
        self._site_positions = integers(np.concatenate([graph.lo_hi, graph.hi_lo])[order])
        self._diagonal = integers(graph.diagonal)
        self._fluxes = cp.empty((n_faces, 3), dtype=np.float64)
        self._slopes = cp.empty((n_faces, 6), dtype=np.float64)
        self.state = cp.empty((n_sites, 3), dtype=np.float64)
        self._candidate = cp.empty((n_sites, 3), dtype=np.float64)
        self._generation = cp.empty(n_sites, dtype=np.float64)
        self._history = cp.empty((n_sites, 2), dtype=np.float64)
        self.row_norm = cp.empty(3 * n_sites, dtype=np.float64)
        self.rhs = cp.empty(3 * n_sites, dtype=np.float64)
        self._status = cp.zeros(_STATUS_WORDS, dtype=np.uint64)
        self._unused = cp.zeros(1, dtype=np.float64)   # pointer of an array the compiled variant never reads
        self._degeneracy = self._ionized = self._unused
        self._inputs = {}    # name -> (host arrays it was built from, device array)
        self.pattern = None
        self._row_start = self.values = None
        self._time_coefficient = np.float64(0.0)
        self._transient = False
        self._site_grid = ((-(-n_sites // _BLOCK),), (_BLOCK,))
        self._face_grid = ((-(-n_faces // _BLOCK),), (_BLOCK,))
        self._site_count, self._face_count = np.int32(n_sites), np.int32(n_faces)

    # --- inputs -------------------------------------------------------------------
    def _input(self, name, sources, shape, build=None, dtype=np.float64):
        """Device array of `build()` (default: the one source array), rebuilt when a source is another object."""
        kept = self._inputs.get(name)
        if kept is not None and len(kept[0]) == len(sources) and all(a is b for a, b in zip(kept[0], sources)):
            return kept[1]
        host = np.ascontiguousarray(sources[0] if build is None else build(), dtype=dtype)
        if host.shape != shape:
            raise ValueError(f"DeviceAssembly: input '{name}' has shape {host.shape}, expected {shape}")
        if kept is not None:
            kept[1].set(host)
            device = kept[1]
        else:
            device = self._cp.array(host)
        self._inputs[name] = (tuple(sources), device)
        return device

    def refresh(self, core) -> None:
        """Take the core's current inputs, statistics and matrix pattern (ValueError when it has unsupported_terms)."""
        terms = unsupported_terms(core)
        if terms:
            raise ValueError(f"DeviceAssembly: no kernel for {', '.join(terms)}")
        cp, sites, faces = self._cp, (self.n_sites,), (self.n_faces,)
        statistics = core.statistics
        self._fermi, self._ionization = bool(statistics.fermi), bool(statistics.ionization)
        self._face_inputs = tuple(self._input(name, (getattr(core, name),), faces)
                                  for name in ('poisson_conductance', 'carrier_n', 'carrier_p'))
        self._site_inputs = tuple(self._input(name, (getattr(core, name),), sites) for name in (
            'cell_area', 'charge_fraction', 'doping', 'n_intrinsic', 'lifetime_n', 'lifetime_p', 'radiative', 'auger_n',
            'auger_p'))
        self._semiconductor = self._input('semiconductor', (core.semiconductor,), sites, dtype=np.bool_)
        self._pinned = self._input('pinned', (core.pinned,), (self.n_sites, 3), dtype=np.bool_)
        self._error_floor = self._input('carrier_error_floor', (core.carrier_error_floor,), (self.n_sites, 2))

        offsets = (core.face_offset_n, core.face_offset_p)
        self._has_offsets = any(offset is not None for offset in offsets)
        self._offsets = self._unused
        if self._has_offsets:
            self._offsets = self._input('offsets', offsets, (self.n_faces, 2), lambda: np.stack(
                [np.zeros(self.n_faces) if offset is None else offset for offset in offsets], axis=1))
        self._has_saturation = core._saturation is not None
        self._saturation = self._unused
        if self._has_saturation:
            self._saturation = self._input('saturation', (core._saturation,), (self.n_faces, 4),
                                           lambda: self._dense_saturation(core._saturation))

        self._statistics_inputs = None
        if self._fermi or self._ionization:
            log_dos = (statistics.log_dos_n, statistics.log_dos_p)
            levels = dopants = table_g = table_slope = self._unused
            if self._ionization:
                level_arrays = (statistics.donor_log, statistics.acceptor_log)
                dopant_arrays = (statistics.donors, statistics.acceptors)
                pair = (self.n_sites, 2)
                levels = self._input('levels', level_arrays, pair, lambda: np.stack(level_arrays, axis=1))
                dopants = self._input('dopants', dopant_arrays, pair, lambda: np.stack(dopant_arrays, axis=1))
                if self._ionized is self._unused:
                    self._ionized = cp.empty((self.n_sites, 4), dtype=np.float64)
            if self._fermi:
                nodes = fermi_dirac._TABLE_G.shape
                table_g = self._input('table_g', (fermi_dirac._TABLE_G,), nodes)
                table_slope = self._input('table_slope', (fermi_dirac._TABLE_SLOPE,), nodes)
                if self._degeneracy is self._unused:
                    self._degeneracy = cp.empty((self.n_sites, 4), dtype=np.float64)
            self._statistics_inputs = (self._semiconductor,
                                       self._input('log_dos', log_dos, (self.n_sites, 2),
                                                   lambda: np.stack(log_dos, axis=1)),
                                       levels, dopants, table_g, table_slope)

        self._density_scale = np.float64(core.scale)
        self._thermal_voltage = np.float64(core.vt)
        self._charge_scale = np.float64(ELEMENTARY_CHARGE * core.scale)
        pattern = core._pattern(core.newton_layout, 3, core.pinned.ravel())
        if pattern is not self.pattern:
            if pattern.indptr.dtype != np.int32:
                raise ValueError(f'DeviceAssembly: the matrix needs int32 row starts, got {pattern.indptr.dtype}')
            self._row_start = cp.asarray(pattern.indptr)
            self.values = None   # freed before the new one
            self.values = cp.empty(pattern.nnz, dtype=np.float64)
            self.pattern = pattern

    def _dense_saturation(self, parts):
        """(F, 4) x / |du| slope (0: no saturation) and beta (1) per face of electrons, then holes."""
        dense = np.zeros((self.n_faces, 4))
        dense[:, 1::2] = 1.0
        for carrier, (faces, slope, beta) in enumerate(parts):
            dense[faces, 2 * carrier], dense[faces, 2 * carrier + 1] = slope, beta
        return dense

    def load(self, state, generation, time_term) -> None:
        """Upload the start state (N, 3), the scaled generation (N,) and the transient term (c, h (N, 2)) or None."""
        self.state.set(np.ascontiguousarray(state, dtype=np.float64))
        self._generation.set(np.ascontiguousarray(generation, dtype=np.float64))
        self._transient = time_term is not None
        if self._transient:
            coefficient, history = time_term
            self._time_coefficient = np.float64(coefficient)
            self._history.set(np.ascontiguousarray(history, dtype=np.float64))

    # --- launches -----------------------------------------------------------------
    def assemble(self, jacobian) -> None:
        """Queue the system of self.state: rhs = -residual / row_norm, with jacobian also the equilibrated CSR values and
        row_norm (without: the row norms of the last Jacobian stay, a chord step). Resets the status words."""
        self._status.fill(0)
        jacobian, fermi, ionization = bool(jacobian), self._fermi, self._ionization
        if self._statistics_inputs is not None:
            _kernel('carrier_statistics', FERMI=fermi, IONIZATION=ionization)(
                *self._site_grid, (self.state, *self._statistics_inputs, self._degeneracy, self._ionized, self._status,
                                   self._site_count))
        _kernel('face_terms', JACOBIAN=jacobian, FERMI=fermi, OFFSETS=self._has_offsets,
                SATURATION=self._has_saturation)(
            *self._face_grid, (self.state, self._face_lo, self._face_hi, *self._face_inputs, self._offsets,
                               self._saturation, self._degeneracy, self._fluxes, self._slopes, self._thermal_voltage,
                               self._charge_scale, self._face_count))
        _kernel('carrier_rows', JACOBIAN=jacobian, FERMI=fermi, IONIZATION=ionization, TIME=self._transient)(
            *self._site_grid, (self.state, self._generation, self._history, self._fluxes, self._slopes,
                               self._degeneracy, self._ionized, self._face_inputs[0], self._site_start,
                               self._site_split, self._site_faces, self._site_positions, self._diagonal,
                               self._row_start, *self._site_inputs, self._semiconductor, self._pinned, self.values,
                               self.row_norm, self.rhs, self._status, self._density_scale, self._thermal_voltage,
                               self._charge_scale, self._time_coefficient, self._site_count))

    def propose(self, solution) -> None:
        """Queue the candidate state of a Newton solution (3 N,) (accept makes it the state)."""
        if solution.shape != self.rhs.shape or solution.dtype != np.float64 or not solution.flags.c_contiguous:
            raise ValueError(f'DeviceAssembly: the solution must be a contiguous float64 {self.rhs.shape} array, got '
                             f'{solution.dtype} {solution.shape}')
        _kernel('newton_update')(*self._site_grid, (self.state, solution, self._error_floor, self._pinned,
                                                    self._candidate, self._status, self._site_count))

    def accept(self) -> None:
        """The candidate becomes the state (buffers swapped)."""
        self.state, self._candidate = self._candidate, self.state

    def read_status(self) -> np.ndarray:
        """Host copy of the status words (a sync); RuntimeError when an inverse F_1/2 did not converge, as
        fermi_dirac.inverse_fermi_half raises."""
        status = self._status.get()
        if status[_BAD_INVERSE]:
            raise RuntimeError(f'inverse_fermi_half: Newton did not converge in {fermi_dirac._INVERSE_ITERATIONS} '
                               'iterations (device carrier statistics)')
        return status

    # --- comparison with the host route ---------------------------------------------
    def host_system(self, jacobian=True):
        """Host (residual (N, 3), unequilibrated CSR values or None) of self.state from the kernels, held rows 0 and a
        unit diagonal (self-test and profiler: DriftDiffusionCore._coupled_system on its pattern). Without jacobian the
        residual-only kernels run on the row norms of an earlier assemble(True)."""
        self.assemble(jacobian)
        self.read_status()
        norm = self.row_norm.get()
        residual = -(self.rhs.get() * norm).reshape(self.n_sites, 3)
        return residual, (self.values.get() * norm[self.pattern.slot_rows] if jacobian else None)


class DeviceNewtonWork:
    """Evaluator of one DriftDiffusionCore._newton call on its DeviceAssembly (the host one: drift_diffusion.
    _HostNewtonWork): the state goes up once at the start and comes back only from result()."""

    def __init__(self, core, state, targets, generation):
        if core._device_assembly is None:
            core._device_assembly = DeviceAssembly(core)
        self._core, self._assembly = core, core._device_assembly
        self._assembly.refresh(core)
        start = np.array(state, dtype=np.float64)
        start[core.pinned] = targets[core.pinned]
        self._assembly.load(start, generation, core.time_term)

    def assemble(self, jacobian) -> bool:
        """Assemble the current state's system; False when it is not finite. A residual-only one (chord step) answers
        True unread: update() reports it."""
        self._assembly.assemble(jacobian)
        return not (jacobian and self._assembly.read_status()[_BAD_SYSTEM])

    def solve(self):
        """(solution, chord) of the assembled system on a new factorisation."""
        assembly = self._assembly
        solution, factor = self._core._equilibrated_solve(assembly.pattern, assembly.values, assembly.rhs, 3)
        return solution, (factor, assembly.row_norm)

    def chord_solve(self, chord):
        """Solution on the last factor (its row norms already divide the right-hand side), None when it is gone."""
        return self._core._kept_factor_solve(chord[0], self._assembly.rhs)

    def update(self, solution):
        """NewtonUpdate of the solution on a candidate state; None when the system of a chord step was not finite."""
        self._assembly.propose(solution)
        status = self._assembly.read_status()
        if status[_BAD_SYSTEM]:
            return None
        delta_finite = not status[_BAD_DELTA]
        error = float(status[_ERROR:_ERROR + 1].view(np.float64)[0]) if delta_finite else math.inf
        return NewtonUpdate(delta_finite, error, not status[_BAD_CARRIERS])

    def accept(self) -> None:
        """Take the last candidate state."""
        self._assembly.accept()

    def result(self) -> np.ndarray:
        """Host (N, 3) copy of the state (the only one: outputs, contact currents, small-signal and the transient
        history read the host state)."""
        return self._assembly.state.get()
