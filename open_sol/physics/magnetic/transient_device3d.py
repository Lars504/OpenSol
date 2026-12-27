"""Newton loop of magnetic_fields_transient_3d (solver_transient_fem3d.MagneticTransientFEMPhysics3D) on the gpu backend
with a cuDSS 'linear' factor: per iteration the flux density, B-H law, internal force, energy and tangent blocks of the
saturating Nedelec elements (degree 1 / 2, straight) by own kernels, the operator summed on a fixed device CSR pattern
and handed to cuDSS as device values, the residual and the Armijo line search on device vectors. The scheme, formulas,
stopping rules and messages are those of the host route (_newton, _nonlinear_terms, _tangent_operator, _solve_system
there: the reference form, used by the cpu backend); only the summation order differs. The point law is the kernel
source of transient_device (curve_law_source).

Which models run here: MagneticTransientFEMPhysics3D._uses_device_newton, the one predicate. The linear elements, the
gauge and the eddy masses are constant matrices (only the saturating elements are evaluated); solid-conductor borders,
voltage-driven coils (Schur complement on the port responses), circuit ports (core.circuit, host right-hand sides) and
the external fields' lift are terms of the device operator and vectors.

One host read per Newton iteration: the solve's direction is evaluated in full (force, energy, residual) at step 1, so
an accepted full step is the next iterate's evaluation. Each halving of the line search reads the energy alone, the
accepted shorter step its evaluation. An 'auto' back end whose cuDSS refuses the operator finishes the step on host
SuperLU factors; the next step takes the host route."""
import functools
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import MU0
from ...core.iteration_log import active_log
from ...fem.elements3d import tetrahedron_geometry
from .solver_transient_fem3d import NONLINEAR_CHUNK
from .system_fem import ARMIJO_FRACTION, ENERGY_ROUNDING, MIN_STEP
from .transient_device import (BLOCK_THREADS, DeviceTangentFactor, curve_law_source, curve_table, filled_source,
                               launch_items)
from .transient_points3d import rule_basis

REDUCTION_BLOCKS = 1024   # most blocks of a reduction's first stage (one partial per block and value)
MAX_REDUCED = 6           # most values of one reduction
# host copy of an evaluation: energy int w dV [J], largest |B|^2 [T^2], largest |residual|, |loads|, |internal force|
ENERGY, PEAK_SQUARED, RESIDUAL, LOADS, INTERNAL = range(5)
N_TERMS = 5
# host copy of the search terms: residual . d, x . C x, loads . x, d . C x, d . C d, loads . d (C the constant operator)
SLOPE, STATE_ENERGY, LOAD_WORK, CROSS_ENERGY, DIRECTION_ENERGY, LOAD_RATE = range(6)
N_SEARCH = 6

_ELEMENT_KERNELS = ('element_terms', 'element_energy', 'flux_peak', 'tangent_blocks')
_VECTOR_KERNELS = ('residual_terms', 'search_terms', 'reduce_partials')

# Two-stage reductions of n_values values per item: the first n_sums summed, the others by maximum (a NaN stays):
# a kernel folds each block's THREADS lanes into one row of partials (blocks, n_values), reduce_partials the rows.
_REDUCTION_SOURCE = r"""
#define THREADS __THREADS__
#define MAX_REDUCED __MAX_REDUCED__

__device__ inline double nan_max(double a, double b) { return (a != a || a >= b) ? a : b; }

// lanes (n_values, THREADS), shared memory: every row folded into its first entry
__device__ inline void fold_block(double* lanes, int n_values, int n_sums) {
    const int t = (int)threadIdx.x;
    __syncthreads();
    for (int half = THREADS / 2; half > 0; half >>= 1) {
        if (t < half)
            for (int k = 0; k < n_values; ++k) {
                double* row = lanes + k * THREADS;
                row[t] = k < n_sums ? row[t] + row[t + half] : nan_max(row[t], row[t + half]);
            }
        __syncthreads();
    }
}

__device__ inline void store_partials(double* lanes, int n_values, int n_sums, double* partials) {
    fold_block(lanes, n_values, n_sums);
    if (threadIdx.x == 0)
        for (int k = 0; k < n_values; ++k) partials[(long long)blockIdx.x * n_values + k] = lanes[k * THREADS];
}
"""

_VECTOR_SOURCE = r"""
// internal = the free rows of force, 0 on the border rows; maxima of |internal + product - loads|, |loads|, |internal|
extern "C" __global__ void residual_terms(long long n, long long n_free, const long long* free_dofs,
                                          const double* force, const double* product, const double* loads,
                                          double* internal, double* partials) {
    __shared__ double lanes[3 * THREADS];
    const long long stride = (long long)gridDim.x * blockDim.x;
    double residual = 0.0, load = 0.0, inner = 0.0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const double value = i < n_free ? force[free_dofs[i]] : 0.0;
        internal[i] = value;
        residual = nan_max(residual, fabs(value + product[i] - loads[i]));
        load = nan_max(load, fabs(loads[i]));
        inner = nan_max(inner, fabs(value));
    }
    lanes[threadIdx.x] = residual;
    lanes[THREADS + threadIdx.x] = load;
    lanes[2 * THREADS + threadIdx.x] = inner;
    store_partials(lanes, 3, 0, partials);
}

// sums of (internal + C x - loads) . d, x . C x, loads . x, d . C x, d . C d, loads . d
extern "C" __global__ void search_terms(long long n, const double* state, const double* direction,
                                        const double* internal, const double* state_product,
                                        const double* direction_product, const double* loads, double* partials) {
    __shared__ double lanes[6 * THREADS];
    const long long stride = (long long)gridDim.x * blockDim.x;
    double sums[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const double x = state[i], d = direction[i], cx = state_product[i], load = loads[i];
        sums[0] += (internal[i] + cx - load) * d;
        sums[1] += x * cx;
        sums[2] += load * x;
        sums[3] += d * cx;
        sums[4] += d * direction_product[i];
        sums[5] += load * d;
    }
    for (int k = 0; k < 6; ++k) lanes[k * THREADS + threadIdx.x] = sums[k];
    store_partials(lanes, 6, 6, partials);
}

// out (n_values,) of the rows partials (blocks, n_values); one block
extern "C" __global__ void reduce_partials(const double* partials, int blocks, int n_values, int n_sums, double* out) {
    __shared__ double lanes[MAX_REDUCED * THREADS];
    const int t = (int)threadIdx.x;
    for (int k = 0; k < n_values; ++k) {
        double total = 0.0;
        for (int b = t; b < blocks; b += THREADS) {
            const double value = partials[(long long)b * n_values + k];
            total = k < n_sums ? total + value : nan_max(total, value);
        }
        lanes[k * THREADS + t] = total;
    }
    fold_block(lanes, n_values, n_sums);
    if (t == 0)
        for (int k = 0; k < n_values; ++k) out[k] = lanes[k * THREADS];
}
"""

# Element kernels, one thread per saturating element: values the full dof vector, dofs (e, NL), piola (e, 3, 3) = J /
# det J of the affine map (B = piola . reference curl; ascending node orientation: no dof signs), measure (e,) |det J|,
# code / nu / js / table / table_start the law of curve_terms. The reference curls (NQ, NL, 3) and rule weights of the
# Nedelec degree are compiled in.
_ELEMENT_SOURCE = r"""
#define NQ __NQ__
#define NL __NL__
__constant__ double RULE_WEIGHTS[NQ] = {__RULE_WEIGHTS__};
__constant__ double CURLS[NQ * NL * 3] = {__CURLS__};

// B at rule point q from the element's dof values a and its map P
__device__ inline void point_flux(int q, const double* a, const double* P, double* B) {
    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
    for (int n = 0; n < NL; ++n) {
        const int slot = 3 * (q * NL + n);
        r0 += CURLS[slot] * a[n];
        r1 += CURLS[slot + 1] * a[n];
        r2 += CURLS[slot + 2] * a[n];
    }
    for (int c = 0; c < 3; ++c) B[c] = P[3 * c] * r0 + P[3 * c + 1] * r1 + P[3 * c + 2] * r2;
}

// one element: energy += int w dV, peak = max |B|^2, with WITH_FORCE also force += int H . curl W dV (H pulled back by
// P^T, then the reference curls)
template <bool WITH_FORCE>
__device__ inline void element_pass(long long e, const double* values, const int* dofs, const double* piola,
                                    const double* measure, const int* code, const double* nu, const double* js,
                                    const double* table, const int* table_start, double* force, double* energy,
                                    double* peak) {
    const int* local = dofs + NL * e;
    const double* P = piola + 9 * e;
    double a[NL], f[NL];
    for (int n = 0; n < NL; ++n) {
        a[n] = values[local[n]];
        f[n] = 0.0;
    }
    for (int q = 0; q < NQ; ++q) {
        double B[3];
        point_flux(q, a, P, B);
        const double squared = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
        const CurveTerms terms = curve_terms(sqrt(squared), code[e], nu[e], js[e], table, table_start);
        const double w = RULE_WEIGHTS[q] * measure[e];
        *energy += w * terms.energy;
        *peak = nan_max(*peak, squared);
        if (WITH_FORCE) {
            const double h = w * terms.secant;
            const double g0 = h * (P[0] * B[0] + P[3] * B[1] + P[6] * B[2]);
            const double g1 = h * (P[1] * B[0] + P[4] * B[1] + P[7] * B[2]);
            const double g2 = h * (P[2] * B[0] + P[5] * B[1] + P[8] * B[2]);
            for (int n = 0; n < NL; ++n) {
                const int slot = 3 * (q * NL + n);
                f[n] += CURLS[slot] * g0 + CURLS[slot + 1] * g1 + CURLS[slot + 2] * g2;
            }
        }
    }
    if (WITH_FORCE)
        for (int n = 0; n < NL; ++n) atomicAdd(force + local[n], f[n]);
}

// force += of every element; partials of (energy, max |B|^2)
extern "C" __global__ void element_terms(long long n_elements, const double* values, const int* dofs,
                                         const double* piola, const double* measure, const int* code, const double* nu,
                                         const double* js, const double* table, const int* table_start, double* force,
                                         double* partials) {
    __shared__ double lanes[2 * THREADS];
    const long long stride = (long long)gridDim.x * blockDim.x;
    double energy = 0.0, peak = 0.0;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < n_elements; e += stride)
        element_pass<true>(e, values, dofs, piola, measure, code, nu, js, table, table_start, force, &energy, &peak);
    lanes[threadIdx.x] = energy;
    lanes[THREADS + threadIdx.x] = peak;
    store_partials(lanes, 2, 1, partials);
}

// partials of (energy, max |B|^2) alone: the halvings of the line search
extern "C" __global__ void element_energy(long long n_elements, const double* values, const int* dofs,
                                          const double* piola, const double* measure, const int* code,
                                          const double* nu, const double* js, const double* table,
                                          const int* table_start, double* partials) {
    __shared__ double lanes[2 * THREADS];
    const long long stride = (long long)gridDim.x * blockDim.x;
    double energy = 0.0, peak = 0.0;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < n_elements; e += stride)
        element_pass<false>(e, values, dofs, piola, measure, code, nu, js, table, table_start, 0, &energy, &peak);
    lanes[threadIdx.x] = energy;
    lanes[THREADS + threadIdx.x] = peak;
    store_partials(lanes, 2, 1, partials);
}

// partials of max |curl values|^2 at the rule points (no law)
extern "C" __global__ void flux_peak(long long n_elements, const double* values, const int* dofs, const double* piola,
                                     double* partials) {
    __shared__ double lanes[THREADS];
    const long long stride = (long long)gridDim.x * blockDim.x;
    double peak = 0.0;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < n_elements; e += stride) {
        double a[NL];
        for (int n = 0; n < NL; ++n) a[n] = values[dofs[NL * e + n]];
        for (int q = 0; q < NQ; ++q) {
            double B[3];
            point_flux(q, a, piola + 9 * e, B);
            peak = nan_max(peak, B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
        }
    }
    lanes[threadIdx.x] = peak;
    store_partials(lanes, 1, 0, partials);
}

// blocks (count, NL, NL) = int curl W_i . (nu I + (nu_d - nu) e e^T) curl W_j dV (e = B / |B|, 0 at B = 0) of
// the elements first ... first + count - 1: per point T = w |det J| (nu P^T P + (nu_d - nu) (P^T e)(P^T e)^T)
// between the reference curls
extern "C" __global__ void tangent_blocks(long long count, long long first, const double* values, const int* dofs,
                                          const double* piola, const double* measure, const int* code, const double* nu,
                                          const double* js, const double* table, const int* table_start,
                                          double* blocks) {
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count) return;
    const long long e = first + k;
    const int* local = dofs + NL * e;
    const double* P = piola + 9 * e;
    double a[NL];
    for (int n = 0; n < NL; ++n) a[n] = values[local[n]];
    const double m00 = P[0] * P[0] + P[3] * P[3] + P[6] * P[6], m01 = P[0] * P[1] + P[3] * P[4] + P[6] * P[7];
    const double m02 = P[0] * P[2] + P[3] * P[5] + P[6] * P[8], m11 = P[1] * P[1] + P[4] * P[4] + P[7] * P[7];
    const double m12 = P[1] * P[2] + P[4] * P[5] + P[7] * P[8], m22 = P[2] * P[2] + P[5] * P[5] + P[8] * P[8];
    double T[NQ][6];   // entries 00, 01, 02, 11, 12, 22
    for (int q = 0; q < NQ; ++q) {
        double B[3];
        point_flux(q, a, P, B);
        const double b = sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
        const CurveTerms terms = curve_terms(b, code[e], nu[e], js[e], table, table_start);
        const double scale = b > 0.0 ? 1.0 / b : 1.0;
        const double g0 = scale * (P[0] * B[0] + P[3] * B[1] + P[6] * B[2]);
        const double g1 = scale * (P[1] * B[0] + P[4] * B[1] + P[7] * B[2]);
        const double g2 = scale * (P[2] * B[0] + P[5] * B[1] + P[8] * B[2]);
        const double w = RULE_WEIGHTS[q] * measure[e];
        const double isotropic = w * terms.secant, extra = w * (terms.slope - terms.secant);
        T[q][0] = isotropic * m00 + extra * g0 * g0;
        T[q][1] = isotropic * m01 + extra * g0 * g1;
        T[q][2] = isotropic * m02 + extra * g0 * g2;
        T[q][3] = isotropic * m11 + extra * g1 * g1;
        T[q][4] = isotropic * m12 + extra * g1 * g2;
        T[q][5] = isotropic * m22 + extra * g2 * g2;
    }
    double* out = blocks + (long long)(NL * NL) * k;
    for (int j = 0; j < NL; ++j) {
        double y[NQ][3];   // T curl_j per point
        for (int q = 0; q < NQ; ++q) {
            const int slot = 3 * (q * NL + j);
            const double c0 = CURLS[slot], c1 = CURLS[slot + 1], c2 = CURLS[slot + 2];
            y[q][0] = T[q][0] * c0 + T[q][1] * c1 + T[q][2] * c2;
            y[q][1] = T[q][1] * c0 + T[q][3] * c1 + T[q][4] * c2;
            y[q][2] = T[q][2] * c0 + T[q][4] * c1 + T[q][5] * c2;
        }
        for (int i = 0; i <= j; ++i) {
            double sum = 0.0;
            for (int q = 0; q < NQ; ++q) {
                const int slot = 3 * (q * NL + i);
                sum += CURLS[slot] * y[q][0] + CURLS[slot + 1] * y[q][1] + CURLS[slot + 2] * y[q][2];
            }
            out[i * NL + j] = sum;
            out[j * NL + i] = sum;
        }
    }
}
"""


def _reduction_source() -> str:
    return filled_source(_REDUCTION_SOURCE, THREADS=BLOCK_THREADS, MAX_REDUCED=MAX_REDUCED)


@functools.cache
def _element_kernels(order) -> dict:
    """{name: gpu function} of _ELEMENT_SOURCE for Nedelec degree `order` on the Newton rule (degree 2 x order)
    (compiled at the first use)."""
    from ...core.backend import cp
    rule, _, reference_curls = rule_basis(order, 2 * order)
    n_points, n_local, _ = reference_curls.shape
    weights, curls = (', '.join(repr(float(value)) for value in np.asarray(array).ravel())
                      for array in (rule.weights, reference_curls))
    module = cp.RawModule(code=_reduction_source() + curve_law_source() + filled_source(
        _ELEMENT_SOURCE, NQ=int(n_points), NL=int(n_local), RULE_WEIGHTS=weights, CURLS=curls))
    return {name: module.get_function(name) for name in _ELEMENT_KERNELS}


@functools.cache
def _vector_kernels() -> dict:
    """{name: gpu function} of _VECTOR_SOURCE."""
    from ...core.backend import cp
    module = cp.RawModule(code=_reduction_source() + _VECTOR_SOURCE)
    return {name: module.get_function(name) for name in _VECTOR_KERNELS}


@functools.cache
def _place_kernel():
    """full[dof] = value (distinct int64 dofs)."""
    from ...core.backend import cp
    return cp.ElementwiseKernel('int64 dof, float64 value', 'raw float64 full', 'full[dof] = value;',
                                'transient_magnetic_3d_place')


@functools.cache
def _step_kernel():
    """start + step x direction."""
    from ...core.backend import cp
    return cp.ElementwiseKernel('float64 start, float64 direction, float64 step', 'float64 out',
                                'out = start + step * direction;', 'transient_magnetic_3d_step')


@functools.cache
def _right_side_kernel():
    """J x - (internal + C x - rhs): the Newton system's right-hand side without the port currents."""
    from ...core.backend import cp
    return cp.ElementwiseKernel('float64 tangent, float64 internal, float64 constant, float64 rhs', 'float64 out',
                                'out = tangent - (internal + constant - rhs);', 'transient_magnetic_3d_right_side')


@functools.cache
def _operator_kernel():
    """Values of the factor pattern: slot >= 0 the entry of the full pattern's data, else the conductor border entry
    -1 - slot times the scale."""
    from ...core.backend import cp
    return cp.ElementwiseKernel('S slot, raw float64 data, raw float64 border, float64 scale', 'float64 value',
                                'value = slot >= 0 ? data[slot] : scale * border[-1 - slot];',
                                'transient_magnetic_3d_operator')


@dataclass(eq=False)
class Iterate:
    """One Newton iterate x on the device: x over the free dofs and border rows (n,), the full dof vector with the held
    lift (n_dofs,), the saturating elements' internal force (n_dofs,), its rows of the solve (n,) and C x (n,)."""
    state: object
    full: object
    force: object
    internal: object
    constant_product: object


class Transient3DDeviceNewton(DeviceTangentFactor):
    """Device data of one MagneticTransientFEMPhysics3D build (saturating elements, laws, constant operator parts, the
    fixed factor pattern, port columns) and its cuDSS factor; solve_step is the device form of the physics' _newton.
    Kept across rebuilds of the same structure (matches, then load_materials: the factor keeps its plan)."""

    def __init__(self, physics):
        super().__init__(physics)
        cp = self.cp
        self.dofs = physics.dofs
        self.structure = self._structure_of(physics)
        self.n_dofs = int(physics.dofs.n_dofs)
        self.n_free = int(physics._free.size)
        self.n_border = len(physics._bordered)
        self.size = self.n_free + self.n_border
        self._bind_elements(physics)
        self._free = cp.asarray(physics._free.astype(np.int64))
        self.pattern = physics._pattern.to_device()
        self._bind_factor_pattern(physics)
        self._partials = cp.empty(REDUCTION_BLOCKS * MAX_REDUCED)
        # what one iteration reads: the start's terms, the search terms, max |B|^2 of the direction, the trial's terms
        self._report = cp.empty(2 * N_TERMS + N_SEARCH + 1)
        self._start_terms = self._report[:N_TERMS]
        self._search_terms = self._report[N_TERMS:N_TERMS + N_SEARCH]
        self._direction_peak = self._report[N_TERMS + N_SEARCH:N_TERMS + N_SEARCH + 1]
        self._trial_terms = self._report[N_TERMS + N_SEARCH + 1:]
        self._iterates = [Iterate(cp.zeros(self.size), cp.zeros(self.n_dofs), cp.zeros(self.n_dofs),
                                  cp.zeros(self.size), cp.zeros(self.size)) for _ in range(2)]
        self._rhs, self._loads, self._direction, self._work = (cp.zeros(self.size) for _ in range(4))
        self._direction_full = cp.zeros(self.n_dofs)   # 0 on the held dofs: the lift does not move in a step
        self._tangent_data = self.pattern.zeros()
        self.load_materials()

    @staticmethod
    def _structure_of(physics) -> list:
        """Index arrays the device arrays and patterns depend on besides the material values (on one dof map)."""
        couplings = [_border_positions(physics, conductor) for conductor in physics._bordered]
        return [physics._free, physics._nonlinear, *couplings]

    def matches(self) -> bool:
        """Whether the physics' present build has the structure this object was made for."""
        physics = self.physics
        arrays = self._structure_of(physics)
        return (physics.dofs is self.dofs and len(arrays) == len(self.structure)
                and all(np.array_equal(a, b) for a, b in zip(arrays, self.structure)))

    # --- set-up -------------------------------------------------------------------
    def _bind_elements(self, physics) -> None:
        """Dofs, maps and groups of the saturating elements (the pattern's groups: NONLINEAR_CHUNK elements each)."""
        cp = self.cp
        nonlinear = physics._nonlinear
        self.n_elements = int(nonlinear.size)
        self.order = int(physics.order)
        self.n_local = int(physics.dofs.n_local)
        self._kernels = {**_element_kernels(self.order), **_vector_kernels()}
        geometry = tetrahedron_geometry(physics.domain.mesh, nonlinear)
        self._dofs = cp.asarray(np.ascontiguousarray(physics.dofs.element_dofs[nonlinear], dtype=np.int32))
        self._piola = cp.asarray(np.ascontiguousarray(geometry.jacobian / geometry.determinant[:, None, None]))
        self._measure = cp.asarray(np.abs(geometry.determinant))
        self._groups = [(start, min(NONLINEAR_CHUNK, self.n_elements - start))
                        for start in range(0, self.n_elements, NONLINEAR_CHUNK)]
        self._blocks = cp.empty((self._groups[0][1], self.n_local, self.n_local))   # reused by every group

    def _bind_factor_pattern(self, physics) -> None:
        """Host CSR pattern of the factorised matrix (the free FEM entries and the conductor border), where each of its
        values comes from (_operator_kernel) and the device matrices of the constant operator and the tangent on it."""
        from ...core.backend import cupyx_sparse
        from ...solvers.pcg import DeviceCsrProduct
        cp, pattern = self.cp, physics._pattern
        if self.n_border:
            size = np.int64(self.size)
            rows, columns, _ = self._border_entries(physics)
            free_rows = np.repeat(np.arange(self.n_free, dtype=np.int64), np.diff(pattern.reduced_indptr))
            keys = np.concatenate((free_rows * size + pattern.reduced_indices, rows * size + columns))
            sources = np.concatenate((pattern.reduced_take.astype(np.int64), -1 - np.arange(rows.size)))
            order = np.argsort(keys, kind='stable')   # distinct: the border rows and columns hold no FEM entry
            keys = keys[order]
            index = np.int32 if max(self.size, keys.size) < 2 ** 31 else np.int64
            self.indices = (keys % size).astype(index)
            self.indptr = np.concatenate(([0], np.cumsum(np.bincount(keys // size, minlength=self.size)))).astype(index)
            self._sources = cp.asarray(sources[order])
        else:
            self.indptr, self.indices = pattern.reduced_indptr, pattern.reduced_indices
            self._sources = self.pattern.reduced_take
        if self.indices.size >= 2 ** 31:
            raise ValueError(f'{physics._label()}: {self.indices.size:,} operator entries exceed the int32 indices of '
                             'the gpu products')
        constant = cupyx_sparse.csr_matrix((cp.zeros(self.indices.size), cp.asarray(self.indices),
                                            cp.asarray(self.indptr)), shape=(self.size, self.size))
        tangent = cupyx_sparse.csr_matrix((cp.zeros(self.indices.size), constant.indices, constant.indptr),
                                          shape=(self.size, self.size))
        self._constant, self._tangent = DeviceCsrProduct(constant), DeviceCsrProduct(tangent)

    def _border_entries(self, physics) -> tuple:
        """(rows, columns, values per unit scale) of the conductor border (_bordered_matrix: coupling, corner G)."""
        rows, columns, values = [], [], []
        for k, conductor in enumerate(physics._bordered):
            coupling = conductor.coupling[physics._free]
            nodes = _border_positions(physics, conductor)
            border = np.full(nodes.size, self.n_free + k, dtype=np.int64)
            corner = np.array([self.n_free + k], dtype=np.int64)
            rows += [nodes, border, corner]
            columns += [border, nodes, corner]
            values += [coupling[nodes], coupling[nodes], np.array([conductor.conductance])]
        return np.concatenate(rows), np.concatenate(columns), np.concatenate(values)

    def load_materials(self) -> None:
        """The values of the physics' present build: element laws and curve tables, the constant operator data, the
        conductor border and the port columns."""
        physics, cp = self.physics, self.cp
        self.pattern.host = physics._pattern   # equal index arrays: the earlier build's host pattern is freed
        self._code = cp.asarray(physics._nonlinear_curve.astype(np.int32))
        self._nu = cp.asarray(1.0 / (MU0 * np.asarray(physics._nonlinear_mu, dtype=np.float64)))
        self._js = cp.asarray(np.ascontiguousarray(physics._nonlinear_polarization, dtype=np.float64))
        table, table_start = curve_table(physics._curves)
        self._table, self._table_start = cp.asarray(table), cp.asarray(table_start)
        self._linear_data = cp.asarray(physics._curl_data + physics._gauge_data)
        self._sigma_data = cp.asarray(physics._sigma_data)
        self._constant_data = None
        self.scale = None   # c0 / dt of the constant operator, set by set_scale
        self._border_values = cp.asarray(self._border_entries(physics)[2]) if self.n_border else cp.zeros(1)
        self._bind_ports(physics)

    def _bind_ports(self, physics) -> None:
        """The devices whose current is a solve's result (voltage- and circuit-driven coils, circuit-driven conductors)
        and their columns (ports, n) of _port_load per ampere; the voltage-driven coils (never beside a circuit)."""
        items, columns = [], []
        for coil in physics.coils:
            if coil.drive != 'current':
                items.append(coil)
                columns.append(np.concatenate((coil.load[physics._free], np.zeros(self.n_border))))
        for position, conductor in enumerate(physics._bordered):
            if conductor.drive == 'circuit':
                column = np.zeros(self.size)
                column[self.n_free + position] = 1.0 / conductor.current_factor
                items.append(conductor)
                columns.append(column)
        self._port_items = items
        self._port_columns = self.cp.asarray(np.stack(columns)) if items else None
        self._voltage_coils = [coil for coil in items if coil.drive == 'voltage']
        # the port responses of the present factor, then the solution without port currents
        self._port_solutions = (self.cp.empty((len(items) + 1, self.size)) if self._voltage_coils else None)

    def set_scale(self, scale) -> None:
        """The constant operator K_linear + M_alpha + scale M_sigma (+ border) at scale = c0 / dt [1/s]."""
        if scale != self.scale:
            self.scale = float(scale)
            self._constant_data = self._linear_data + self.scale * self._sigma_data
            self._write_operator(self._constant_data, self._constant)

    def _write_operator(self, data, product) -> None:
        _operator_kernel()(self._sources, data, self._border_values, self.scale, product.matrix.data)

    # --- evaluation ---------------------------------------------------------------
    def _element_args(self, full) -> tuple:
        return (full, self._dofs, self._piola, self._measure, self._code, self._nu, self._js, self._table,
                self._table_start)

    def _reduced(self, name, count, args, n_values, n_sums, out) -> None:
        """Kernel `name` over `count` items (its first argument), its partials reduced into out (n_values,): the first
        n_sums values by sum, the others by maximum."""
        blocks = max(1, min(REDUCTION_BLOCKS, -(-int(count) // BLOCK_THREADS)))
        self._kernels[name]((blocks,), (BLOCK_THREADS,), (np.int64(count), *args, self._partials))
        self._kernels['reduce_partials']((1,), (BLOCK_THREADS,), (self._partials, np.int32(blocks), np.int32(n_values),
                                                                  np.int32(n_sums), out))

    def _place(self, iterate) -> None:
        """The free entries of the iterate's full vector (the held ones keep the step's lift)."""
        _place_kernel()(self._free, iterate.state[:self.n_free], iterate.full)

    def evaluate(self, iterate, terms) -> None:
        """Internal force, C x and the terms (N_TERMS,) of the iterate at the present loads."""
        iterate.force.fill(0.0)
        self._reduced('element_terms', self.n_elements, (*self._element_args(iterate.full), iterate.force), 2, 1,
                      terms[:2])
        self._constant.apply(iterate.state, iterate.constant_product)
        self._reduced('residual_terms', self.size, (np.int64(self.n_free), self._free, iterate.force,
                                                    iterate.constant_product, self._loads, iterate.internal), 3, 0,
                      terms[2:])

    def energy(self, iterate) -> float:
        """int w dV [J] of the saturating elements at the iterate (one host read)."""
        self._reduced('element_energy', self.n_elements, self._element_args(iterate.full), 2, 1, self._trial_terms[:2])
        return float(self.cp.asnumpy(self._trial_terms[:2])[0])

    def direction_terms(self, current) -> None:
        """max |curl d|^2 over the saturating rule points and the search terms of the direction d from `current`."""
        _place_kernel()(self._free, self._direction[:self.n_free], self._direction_full)
        self._reduced('flux_peak', self.n_elements, (self._direction_full, self._dofs, self._piola), 1, 0,
                      self._direction_peak)
        self._reduced('search_terms', self.size, (current.state, self._direction, current.internal,
                                                  current.constant_product, self._constant(self._direction),
                                                  self._loads), N_SEARCH, N_SEARCH, self._search_terms)

    # --- operator -----------------------------------------------------------------
    def tangent(self, iterate) -> None:
        """The tangent operator at the iterate: the constant data plus the element blocks, group by group."""
        self.cp.copyto(self._tangent_data, self._constant_data)
        for group, (first, count) in enumerate(self._groups):
            blocks = self._blocks[:count]
            launch_items(self._kernels['tangent_blocks'], count,
                         (np.int64(count), np.int64(first), *self._element_args(iterate.full), blocks))
            self.pattern.add(self._tangent_data, group, blocks)
        self._write_operator(self._tangent_data, self._tangent)

    def factorize(self) -> None:
        """Factorise the tangent operator (refreshed on the kept cuDSS plan; its first solve is the check)."""
        self._factor_values = self._tangent.matrix.data
        self._factorize_values()

    def solution(self, current, time, dt):
        """x + d at the factorised tangent of `current`: the ports closed as in _solve_system (the voltage-driven
        coils here, a circuit through core.circuit), their currents left on the devices and in the loads."""
        right_side = _right_side_kernel()(self._tangent(current.state), current.internal, current.constant_product,
                                          self._rhs, self._work)
        solution = self._solve(right_side, time, dt)
        if self._voltage_coils:
            solution = self._with_voltage_coils(solution, time)
        if self._port_items:
            currents = np.array([float(np.real(item.circuit_current)) for item in self._port_items])
            self.cp.add(self._rhs, self.cp.asarray(currents) @ self._port_columns, out=self._loads)
        return solution

    def _with_voltage_coils(self, solution, time):
        """solution plus the port responses times the currents I = Z^-1 (V(t) - V_open) of the voltage-driven coils (one
        host read of columns . (responses, solution))."""
        cp, coils, block = self.cp, self._voltage_coils, self._port_solutions
        count = len(coils)
        for position in range(count):
            block[position] = self._device_solve(self._port_columns[position])
        block[count] = solution
        products = self.scale * cp.asnumpy(self._port_columns @ block.T)   # (ports, ports + 1)
        impedance = products[:, :count] + np.diag([coil.resistance for coil in coils])
        open_voltage = products[:, count] + self._voltage_offsets
        currents = np.linalg.solve(impedance, np.array([coil.prescribed(time) for coil in coils]) - open_voltage)
        for coil, current in zip(coils, currents):
            coil.circuit_current = complex(current)
        return solution + cp.asarray(currents) @ block[:count]

    # --- Newton loop ----------------------------------------------------------------
    def begin_step(self, state, rhs, scale):
        """Upload the step's start x and right-hand side (host (n,), without port currents) and the lift on the held
        dofs; -> the start iterate, evaluated into the report's start terms."""
        cp, physics = self.cp, self.physics
        self.set_scale(scale)
        self._rhs[...] = cp.asarray(rhs)
        self._loads[...] = self._rhs
        if physics._step_lift is not None:   # else the held entries stay 0 (external fields are never removed)
            held = np.zeros(self.n_dofs)
            held[physics._lift_rows] = physics._step_lift[physics._lift_rows]
            self._iterates[0].full[...] = cp.asarray(held)
            self._iterates[1].full[...] = self._iterates[0].full
        if self._voltage_coils:   # per coil: s load . (held lift) - load . history / dt
            _, dt, history = physics._step_context
            lift = physics._step_lift
            self._voltage_offsets = np.array([
                (0.0 if lift is None else self.scale * float(coil.load @ lift)) - float(coil.load @ history) / dt
                for coil in self._voltage_coils])
        current = self._iterates[0]
        current.state[...] = cp.asarray(state)
        self._place(current)
        self.evaluate(current, self._start_terms)
        return current

    def _move(self, trial, current, step) -> None:
        """trial = current + step x direction."""
        _step_kernel()(current.state, self._direction, step, trial.state)
        self._place(trial)

    def solve_step(self, state, rhs, scale, time, dt) -> tuple:
        """(host x, iterations) of the step to `time` from the host start `state`: _newton's loop, its Armijo search on
        Phi and its stopping rule."""
        cp, physics = self.cp, self.physics
        log, stream = active_log(), physics._newton_stream()
        current = self.begin_step(state, rhs, scale)
        trial = self._iterates[1]
        terms = None   # host evaluation terms of `current`
        iterations = 0
        while True:
            self.tangent(current)
            self.factorize()
            if physics.circuit is not None:
                physics.circuit.operator_changed()
            cp.subtract(self.solution(current, time, dt), current.state, out=self._direction)
            self.direction_terms(current)
            self._move(trial, current, 1.0)
            self.evaluate(trial, self._trial_terms)
            report = cp.asnumpy(self._report)
            if terms is None:
                terms = report[:N_TERMS]
                if log is not None:
                    log.add(stream, 0, _residual_size(terms)[0])
            search = report[N_TERMS:N_TERMS + N_SEARCH]
            trial_terms = report[N_TERMS + N_SEARCH + 1:]
            step = self._line_search(trial, current, terms, search, float(trial_terms[ENERGY]), iterations, time)
            if step < 1.0:
                self.evaluate(trial, self._trial_terms)
                trial_terms = cp.asnumpy(self._trial_terms)
            step_flux = step * math.sqrt(report[N_TERMS + N_SEARCH])
            current, trial, terms = trial, current, trial_terms
            iterations += 1
            change = step_flux / max(math.sqrt(terms[PEAK_SQUARED]), 1e-300)
            relative, largest, norm_scale = _residual_size(terms)
            if log is not None:
                log.add(stream, iterations, relative)
            if largest <= physics.tolerance * norm_scale and change <= physics.tolerance:
                # _bookkeeping reads the nonlinear force of the held rows (external fields) alone
                physics._last_force = None if physics._lift_rows is None else cp.asnumpy(current.force)
                return cp.asnumpy(current.state), iterations
            if iterations >= physics.max_iterations:
                raise RuntimeError(physics._not_converged_text(time, relative, change))

    def _line_search(self, trial, current, terms, search, trial_energy, iterations, time) -> float:
        """Accepted step of the Armijo search on Phi (_newton: halved from 1 down to MIN_STEP; no search uphill of a
        round-off slope), `trial` moved there; trial_energy: int w dV at step 1."""
        slope = float(search[SLOPE])
        if not slope < 0.0:
            return 1.0
        start = float(terms[ENERGY]) + 0.5 * float(search[STATE_ENERGY]) - float(search[LOAD_WORK])
        slack = ENERGY_ROUNDING * (abs(start) + abs(float(search[LOAD_WORK])) + abs(slope))
        step = 1.0
        while True:
            trial_phi = (trial_energy + 0.5 * float(search[STATE_ENERGY]) + step * float(search[CROSS_ENERGY])
                         + 0.5 * step * step * float(search[DIRECTION_ENERGY])
                         - (float(search[LOAD_WORK]) + step * float(search[LOAD_RATE])))
            if trial_phi <= start + ARMIJO_FRACTION * step * slope + slack or step <= MIN_STEP:
                break
            step *= 0.5
            self._move(trial, current, step)
            trial_energy = self.energy(trial)
        if trial_phi > start + slack:
            raise RuntimeError(self.physics._no_decrease_text(time, iterations))
        return step


def _residual_size(terms) -> tuple:
    """(relative residual, largest |residual|, the norm scale max(|loads|, |internal force|)) of evaluation terms."""
    largest = float(terms[RESIDUAL])
    norm_scale = max(float(terms[LOADS]), float(terms[INTERNAL]), 1e-300)
    return largest / norm_scale, largest, norm_scale


def _border_positions(physics, conductor) -> np.ndarray:
    """Positions in the free dofs of the conductor elements' dofs (int64, ascending): the structural support of its
    coupling (its values may cancel to 0 or to round-off from one build to the next)."""
    return np.flatnonzero(np.isin(physics._free, physics.dofs.element_dofs[conductor.elements])).astype(np.int64)
