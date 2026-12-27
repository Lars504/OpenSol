"""Newton loop of magnetic_fields_transient (solver_transient_fem.MagneticTransientFEMPhysics) on the gpu backend with a
cuDSS 'linear' factor: per iteration the element field, material law, internal force and tangent blocks by own kernels,
the operator summed on a fixed device CSR pattern and handed to cuDSS as device values, the residual norms and the line
search on device vectors. The scheme, the formulas and the stopping rules are those of the host route (_constitutive,
_tangent_matrix, _residual_norm, _solve_field there: the reference form, used by the cpu backend); only the summation
order differs.

Which models run here: MagneticTransientFEMPhysics._uses_device_newton, the one predicate. Laws on the device: the
linear elements (with a remanence) and the single-valued curves (saturation_polarization, bh_curve). Jiles-Atherton
elements and nonlinear magnets keep their host law (a state, inner iterations): each evaluation downloads A at their
nodes and uploads their element forces, each assembly their tangent blocks. Moving bands (their dense circle block),
periodic ties, current-driven solid conductors and circuit coils are terms of the device operator and residual.

The system is real symmetric (every tangent is symmetric, the circuit solves real port columns), so the factor is a real
LDL^T; the host route factorises the same matrix as a complex one. An 'auto' back end whose cuDSS refuses the operator
finishes the field solve on host SuperLU factors; the next field solve takes the host route."""
import functools
import math
import weakref
from dataclasses import dataclass

import numpy as np

from ...core.constants import MU0
from ...fem.fixed_pattern import kept_pattern
from ...solvers.cudss_factor import CUDSS_REFUSALS, is_cudss_factor, release_factor
from .saturation import _LOG_SERIES_LIMIT, KINK_BAND
from .solver_transient_fem import (FIELD_ROUNDING, HYSTERETIC, LINEAR, MAGNET, MIN_STEP, RESIDUAL_DECREASE,
                                   SATURATION_CURVE, _Evaluation, clamped_tangent)

LAW_VALUES = 5       # float64 per element of the law array: nu_xx, nu_yy [m/H], B_r x, y [T], J_s [T]
TABLE_VALUES = 5     # float64 per bh_curve node: B [T], H [A/m], dH / dB of the segment above it, energy, node slope
BLOCK_THREADS = 256
_KERNEL_NAMES = ('curl_force', 'curl_fields', 'curve_blocks')

# The single-valued B-H curves at a point, shared with transient_device3d (curve_law_source): saturation_curve_terms and
# tabulated_curve_terms (the node band of KINK_BAND included), term by term. code: the curve index of the solvers
# (SATURATION_CURVE, or k >= 0 the bh_curve k), nu the initial reluctivity [m/H] and js J_s [T] of the element, table
# (nodes, TABLE_VALUES) of all bh_curves with the first node of each in table_start (count + 1,).
_CURVE_LAW_SOURCE = r"""
#define MU0 __MU0__
#define KINK_BAND __KINK_BAND__
#define LOG_SERIES_LIMIT __LOG_SERIES_LIMIT__
#define SATURATION_CURVE (__SATURATION_CURVE__)
#define TABLE __TABLE__

// (secant H / B, differential dH / dB [m/H], int_0^B H dB [J/m^3]) at |B| = b
struct CurveTerms { double secant, slope, energy; };

__device__ inline double x_minus_log1p(double x) {
    if (x < LOG_SERIES_LIMIT) return x * x * (0.5 - x * (1.0 / 3.0 - x * (0.25 - 0.2 * x)));
    return x - log1p(x);
}

__device__ inline CurveTerms saturation_terms(double b, double nu, double js) {
    CurveTerms out;
    const double mu_r = 1.0 / (MU0 * nu);
    if (!(js > 0.0 && mu_r > 1.0)) {
        out.secant = 1.0 / (MU0 * mu_r);
        out.slope = out.secant;
        out.energy = 0.5 * out.secant * b * b;
        return out;
    }
    const double a = MU0 * (mu_r - 1.0) / js;
    const double linear = MU0 + a * (js - b);   // b of mu0 a H^2 + b H - B = 0
    const double root = sqrt(linear * linear + 4.0 * MU0 * a * b);
    out.secant = linear < 0.0 ? (root - linear) / (2.0 * MU0 * (a * b)) : 2.0 / (linear + root);
    const double h = out.secant * b;
    const double scaled = a * h;
    out.slope = 1.0 / (MU0 + js * a / ((1.0 + scaled) * (1.0 + scaled)));
    out.energy = b * h - 0.5 * MU0 * h * h - js * x_minus_log1p(scaled) / a;
    return out;
}

__device__ inline CurveTerms table_terms(double b, const double* nodes, int n) {
    CurveTerms out;
    int low = 0, high = n;   // nodes with B <= b
    while (low < high) {
        const int middle = (low + high) >> 1;
        if (nodes[middle * TABLE] <= b) low = middle + 1; else high = middle;
    }
    int segment = low - 1;
    if (segment < 0) segment = 0;
    if (segment > n - 2) segment = n - 2;
    const double* node = nodes + segment * TABLE;
    const double* last = nodes + (n - 1) * TABLE;
    const double step = b - node[0];
    const double* nearest = step <= node[TABLE] - b ? node : node + TABLE;
    const bool at_node = nearest != nodes && fabs(b - nearest[0]) <= KINK_BAND * nearest[0];
    double field, slope;
    if (b > last[0]) {   // the mu0 extension
        const double excess = b - last[0];
        field = last[1] + excess / MU0;
        out.energy = last[3] + excess * (last[1] + 0.5 * excess / MU0);
        slope = 1.0 / MU0;
    } else {
        field = node[1] + node[2] * step;
        out.energy = node[3] + step * (node[1] + 0.5 * node[2] * step);
        slope = node[2];
    }
    out.slope = at_node ? nearest[4] : slope;
    out.secant = b > 0.0 ? field / b : nodes[TABLE + 1] / nodes[TABLE];
    return out;
}

__device__ inline CurveTerms curve_terms(double b, int code, double nu, double js, const double* table,
                                         const int* table_start) {
    if (code == SATURATION_CURVE) return saturation_terms(b, nu, js);
    return table_terms(b, table + (long long)table_start[code] * TABLE, table_start[code + 1] - table_start[code]);
}
"""

# Element kernels of the P1 curl elements, one thread per element: operator (e, q, 2, 3), weights (e, q), dofs (e, 3),
# code (e,) the curve index of solver_transient_fem, law (e, LAW_VALUES), the curve tables of _CURVE_LAW_SOURCE.
_SOURCE = r"""
#define NQ __NQ__
#define LINEAR (__LINEAR__)
#define HOST_LAW(code) ((code) == (__HYSTERETIC__) || (code) == (__MAGNET__))
#define LAW __LAW__

// H (hx, hy) [A/m] and the energy density [J/m^3] of a device-law element at one rule point
__device__ inline double point_field(double bx, double by, int code, const double* law, const double* table,
                                     const int* table_start, double* hx, double* hy) {
    if (code == LINEAR) {
        const double sx = bx - law[2], sy = by - law[3];
        *hx = law[0] * sx;
        *hy = law[1] * sy;
        return 0.5 * (sx * *hx + sy * *hy);
    }
    const CurveTerms terms = curve_terms(sqrt(bx * bx + by * by), code, law[0], law[4], table, table_start);
    *hx = terms.secant * bx;
    *hy = terms.secant * by;
    return terms.energy;
}

// force += int Q^T H dV of every element with a device law (n_dofs,); the residual-only evaluation
extern "C" __global__ void curl_force(long long n_elements, const double* values, const int* dofs,
                                      const double* curl, const double* weights, const int* code, const double* law,
                                      const double* table, const int* table_start, double* force) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_elements || HOST_LAW(code[e])) return;
    const int* nodes = dofs + 3 * e;
    const double a0 = values[nodes[0]], a1 = values[nodes[1]], a2 = values[nodes[2]];
    double f0 = 0.0, f1 = 0.0, f2 = 0.0;
    for (int q = 0; q < NQ; ++q) {
        const double* Q = curl + (e * NQ + q) * 6;
        double hx, hy;
        point_field(Q[0] * a0 + Q[1] * a1 + Q[2] * a2, Q[3] * a0 + Q[4] * a1 + Q[5] * a2, code[e], law + e * LAW,
                    table, table_start, &hx, &hy);
        const double w = weights[e * NQ + q];
        hx *= w;
        hy *= w;
        f0 += Q[0] * hx + Q[3] * hy;
        f1 += Q[1] * hx + Q[4] * hy;
        f2 += Q[2] * hx + Q[5] * hy;
    }
    atomicAdd(force + nodes[0], f0);
    atomicAdd(force + nodes[1], f1);
    atomicAdd(force + nodes[2], f2);
}

// per element, 4 NQ + 5 values: B (q, 2), H (q, 2), the energy int w dV, the element means of B and H; H, its mean and
// the energy stay 0 on the host-law elements
extern "C" __global__ void curl_fields(long long n_elements, const double* values, const int* dofs,
                                       const double* curl, const double* weights, const int* code, const double* law,
                                       const double* table, const int* table_start, double* fields) {
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_elements) return;
    const int* nodes = dofs + 3 * e;
    const double a0 = values[nodes[0]], a1 = values[nodes[1]], a2 = values[nodes[2]];
    const bool host_law = HOST_LAW(code[e]);
    double* out = fields + e * (4 * NQ + 5);
    double volume = 0.0, energy = 0.0, mean_bx = 0.0, mean_by = 0.0, mean_hx = 0.0, mean_hy = 0.0;
    for (int q = 0; q < NQ; ++q) {
        const double* Q = curl + (e * NQ + q) * 6;
        const double bx = Q[0] * a0 + Q[1] * a1 + Q[2] * a2, by = Q[3] * a0 + Q[4] * a1 + Q[5] * a2;
        const double w = weights[e * NQ + q];
        double hx = 0.0, hy = 0.0;
        if (!host_law) energy += w * point_field(bx, by, code[e], law + e * LAW, table, table_start, &hx, &hy);
        out[2 * q] = bx;
        out[2 * q + 1] = by;
        out[2 * NQ + 2 * q] = hx;
        out[2 * NQ + 2 * q + 1] = hy;
        volume += w;
        mean_bx += w * bx;
        mean_by += w * by;
        mean_hx += w * hx;
        mean_hy += w * hy;
    }
    out[4 * NQ] = energy;
    out[4 * NQ + 1] = mean_bx / volume;
    out[4 * NQ + 2] = mean_by / volume;
    out[4 * NQ + 3] = mean_hx / volume;
    out[4 * NQ + 4] = mean_hy / volume;
}

// (n_curves, 3, 3) blocks int Q^T (nu I + (nu_d - nu) e e^T) Q dV of the elements `positions` (e = B / |B|, 0 at B = 0)
extern "C" __global__ void curve_blocks(long long n_curves, const int* positions, const double* values,
                                        const int* dofs, const double* curl, const double* weights, const int* code,
                                        const double* law, const double* table, const int* table_start,
                                        double* blocks) {
    const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_curves) return;
    const long long e = positions[k];
    const int* nodes = dofs + 3 * e;
    const double a0 = values[nodes[0]], a1 = values[nodes[1]], a2 = values[nodes[2]];
    double sum[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};   // entries 00, 01, 02, 11, 12, 22
    for (int q = 0; q < NQ; ++q) {
        const double* Q = curl + (e * NQ + q) * 6;
        const double bx = Q[0] * a0 + Q[1] * a1 + Q[2] * a2, by = Q[3] * a0 + Q[4] * a1 + Q[5] * a2;
        const double b = sqrt(bx * bx + by * by);
        const CurveTerms terms = curve_terms(b, code[e], law[e * LAW], law[e * LAW + 4], table, table_start);
        const double scale = b > 0.0 ? 1.0 / b : 1.0;
        const double ex = bx * scale, ey = by * scale;
        const double w = weights[e * NQ + q];
        const double isotropic = w * terms.secant, extra = w * (terms.slope - terms.secant);
        double along[3];
        for (int i = 0; i < 3; ++i) along[i] = ex * Q[i] + ey * Q[3 + i];
        int slot = 0;
        for (int i = 0; i < 3; ++i)
            for (int j = i; j < 3; ++j)
                sum[slot++] += isotropic * (Q[i] * Q[j] + Q[3 + i] * Q[3 + j]) + extra * along[i] * along[j];
    }
    double* out = blocks + 9 * k;
    out[0] = sum[0];
    out[1] = out[3] = sum[1];
    out[2] = out[6] = sum[2];
    out[4] = sum[3];
    out[5] = out[7] = sum[4];
    out[8] = sum[5];
}
"""


def filled_source(source, **constants) -> str:
    """Kernel source with every __NAME__ replaced by its constant: a str as it is, a Python number by its repr (floats
    round-trip exactly)."""
    for name, value in constants.items():
        source = source.replace(f'__{name}__', value if isinstance(value, str) else repr(value))
    return source


def curve_law_source() -> str:
    """The filled _CURVE_LAW_SOURCE: put it before the element kernels that call curve_terms."""
    return filled_source(_CURVE_LAW_SOURCE, MU0=float(MU0), KINK_BAND=float(KINK_BAND),
                         LOG_SERIES_LIMIT=float(_LOG_SERIES_LIMIT), SATURATION_CURVE=SATURATION_CURVE,
                         TABLE=TABLE_VALUES)


@functools.cache
def _kernels(points) -> dict:
    """{name: gpu function} of _SOURCE for `points` rule points per element, compiled at the first use."""
    from ...core.backend import cp
    module = cp.RawModule(code=curve_law_source() + filled_source(
        _SOURCE, NQ=int(points), LINEAR=LINEAR, HYSTERETIC=HYSTERETIC, MAGNET=MAGNET, LAW=LAW_VALUES))
    return {name: module.get_function(name) for name in _KERNEL_NAMES}


@functools.cache
def _scatter_kernel():
    """out[slot] += value (int64 slots, float64 values, atomicAdd)."""
    from ...core.backend import cp
    return cp.ElementwiseKernel('int64 slot, float64 value', 'raw float64 out', 'atomicAdd(&out[slot], value);',
                                'transient_magnetic_scatter')


@functools.cache
def _residual_kernel():
    """(force + mass - affine, force, mass) on the free dofs, 0 on the held ones: the three vectors of the residual norm
    and its rounding floor."""
    from ...core.backend import cp
    return cp.ElementwiseKernel(
        'float64 force, float64 mass, float64 affine, uint8 is_free',
        'float64 residual, float64 free_force, float64 free_mass',
        'residual = is_free ? force + mass - affine : 0.0; free_force = is_free ? force : 0.0;'
        ' free_mass = is_free ? mass : 0.0;', 'transient_magnetic_residual')


def launch_items(kernel, count, args) -> None:
    """One thread per item over `count` items."""
    kernel((max(1, -(-int(count) // BLOCK_THREADS)),), (BLOCK_THREADS,), args)


def curve_table(curves) -> tuple:
    """(nodes (n, TABLE_VALUES) float64, first node of each curve (count + 1,) int32) of saturation.BHCurve tables (one
    zero row without any: the kernels then never read it)."""
    if not curves:
        return np.zeros((1, TABLE_VALUES)), np.zeros(1, dtype=np.int32)
    parts = [np.stack([curve.flux_density, curve.field_strength,
                       np.append(curve.segment_slopes, 1.0 / MU0), curve.node_energies, curve.node_slopes], axis=1)
             for curve in curves]
    return np.concatenate(parts), np.cumsum([0] + [len(part) for part in parts]).astype(np.int32)


@dataclass(eq=False)
class HostLawTerms:
    """One host evaluation of the Jiles-Atherton elements (h, first) and the nonlinear magnets (m): the element forces
    ((h + m), 3), the hysteretic elements' mean B, H (h, 2), Newton tangent (h, 2, 2) and trial state, the magnets' H
    (m, q, 2), tangent (m, q, 2, 2), energies (m,) and H along the easy axis (m, q); None where the model has none."""
    force: np.ndarray
    mean_flux: np.ndarray = None
    hysteretic_field: np.ndarray = None
    hysteretic_tangent: np.ndarray = None
    trial: object = None
    magnet_field: np.ndarray = None
    magnet_tangent: np.ndarray = None
    magnet_energy: np.ndarray = None
    magnet_along: np.ndarray = None


@dataclass(eq=False)
class DeviceState:
    """Evaluation at one nodal A (device vectors): A, the border unknowns w = v / scale (k,), the internal force int
    Q^T H dV, scale M A (n_dofs,) and the host-law terms (None without such elements); published(): the host _Evaluation
    of an accepted step."""
    newton: object
    values: object
    border: object
    force: object
    mass_term: object
    host_law: HostLawTerms = None

    def published(self) -> _Evaluation:
        return self.newton.publish(self)


class DeviceTangentFactor:
    """The cuDSS factor of a device Newton loop, refreshed from device values on a fixed host CSR pattern, and its solve
    methods (shared with transient_device3d). A subclass sets indptr, indices, size and _factor_values, then calls
    _factorize_values."""

    def __init__(self, physics):
        from ...core.backend import cp
        self.cp = cp
        self._physics = weakref.ref(physics)   # the physics owns this object: no cycle that would keep the factor
        self.host_solver = physics.host_solver
        self.factor = None
        self._factor_values = None      # device values (factor nnz,) of the operator the factor belongs to
        self.indptr = self.indices = None
        self.size = 0

    @property
    def physics(self):
        return self._physics()

    def _factorize_values(self) -> None:
        self.factor = self.host_solver.factorize_values(self._factor_values, self.indptr, self.indices, real=True,
                                                        symmetric=True, previous=self.factor, defer_check=True)

    def _checked(self, solve):
        """solve(factor); a deferred cuDSS refusal of an 'auto' back end refactorises the operator by host SuperLU
        first (SparseDirectSolver.fall_back), any other raises."""
        try:
            return solve(self.factor)
        except CUDSS_REFUSALS as error:
            if not self.host_solver.fall_back(error, self.size):
                raise
        self._factorize_values()
        return solve(self.factor)

    def solve_host(self, rhs) -> np.ndarray:
        """Host solution of the factorised operator (the circuit's right-hand sides and port columns, all real)."""
        return self._checked(lambda factor: factor.solve_host(rhs))

    def _device_solve(self, rhs):
        """Device solution of the factorised operator for a device right-hand side."""
        cp = self.cp
        return self._checked(lambda factor: factor.solve(rhs) if is_cudss_factor(factor)
                             else cp.asarray(factor.solve_host(cp.asnumpy(rhs))))

    def _solve(self, rhs, time, dt):
        """Device solution of a device right-hand side, the external circuit's coil currents included."""
        cp, physics = self.cp, self.physics
        if physics.circuit is not None:
            solution = physics.circuit.solve_transient(physics, None, cp.asnumpy(rhs), time, dt)
            return cp.asarray(np.ascontiguousarray(np.real(solution)))
        return self._device_solve(rhs)

    @property
    def host_factor_bytes(self):
        return None if self.factor is None else self.factor.host_bytes or 0

    def release(self) -> None:
        """Free the factor (device memory outside the pool); the object factorises anew when used again."""
        release_factor(self.factor)
        self.factor = self._factor_values = None


class TransientDeviceNewton(DeviceTangentFactor):
    """Device data of one MagneticTransientFEMPhysics build (geometry, laws, constant operator parts, the fixed factor
    pattern) and its cuDSS factor; solve_field is the device form of the physics' _solve_field. Kept across rebuilds
    of the same structure (matches, then load_materials: the factor keeps its plan)."""

    def __init__(self, physics):
        super().__init__(physics)
        cp = self.cp
        self.structure = self._structure_of(physics)
        self.n_dofs = int(physics.dofs.n_dofs)
        self.n_elements, self.points = physics._weights.shape
        self._kernels = _kernels(self.points)
        self._dofs = cp.asarray(np.ascontiguousarray(physics._local_dofs, dtype=np.int32))
        self._curl = cp.asarray(np.ascontiguousarray(physics._operator, dtype=np.float64))
        self._weights = cp.asarray(np.ascontiguousarray(physics._weights, dtype=np.float64))
        free_mask = np.zeros(self.n_dofs, dtype=bool)
        free_mask[physics._free] = True
        self._free = cp.asarray(physics._free.astype(np.int64))
        self._free_mask = cp.asarray(free_mask.astype(np.uint8))
        reduction = physics._reduction
        self._column = None if reduction is None else cp.asarray(reduction.column.astype(np.int64))
        self._sign = None if reduction is None else cp.asarray(reduction.sign)
        self.n_field = int(physics._n_unknowns)
        self.n_border = len(physics._bordered)
        self.size = self.n_field + self.n_border
        self._bind_host_laws()
        self._bind_pattern(free_mask)
        self._bind_factor_pattern()
        self._theta = None
        self._band_block = self._band_values = None
        self.load_materials()

    @staticmethod
    def _structure_of(physics) -> tuple:
        """What the device arrays and patterns depend on besides the material values: (objects compared by identity,
        index arrays compared by value)."""
        couplings = [np.flatnonzero(physics._restrict(conductor.coupling[physics._free]))
                     for conductor in physics._bordered]
        return ((physics._local_dofs, physics._operator, physics._reduction, physics.band),
                (physics._free, physics._curve_positions, physics._hysteretic, physics._magnet_positions, *couplings))

    def matches(self) -> bool:
        """Whether the physics' present build has the structure this object was made for."""
        objects, arrays = self._structure_of(self.physics)
        return (len(arrays) == len(self.structure[1])
                and all(a is b for a, b in zip(objects, self.structure[0]))
                and all(np.array_equal(a, b) for a, b in zip(arrays, self.structure[1])))

    # --- set-up -------------------------------------------------------------------
    def _bind_host_laws(self) -> None:
        """The host-law elements (hysteretic, then nonlinear magnets), their distinct nodes and host geometry."""
        physics, cp = self.physics, self.cp
        self._host_positions = np.concatenate((physics._hysteretic, physics._magnet_positions))
        self._n_hysteretic = int(physics._hysteretic.size)
        if not self._host_positions.size:
            return
        nodes, local = np.unique(physics._local_dofs[self._host_positions], return_inverse=True)
        self._host_nodes = cp.asarray(nodes.astype(np.int64))
        self._host_local = local.reshape(-1, 3)
        self._host_dofs = cp.asarray(physics._local_dofs[self._host_positions].ravel().astype(np.int64))
        self._mean_curl = physics._mean_operator[physics._hysteretic]   # (h, 2, 3)
        self._mean_measure = physics._measure[physics._hysteretic]      # (h,)

    def _bind_pattern(self, free_mask) -> None:
        """The FEM pattern in full numbering with the slot maps of the re-assembled elements (curves, host laws)."""
        physics = self.physics
        groups = []
        self._curve_group = self._host_group = None
        if physics._curve_positions.size:
            self._curve_group = len(groups)
            groups.append(physics._local_dofs[physics._curve_positions])
            self._curve_positions = self.cp.asarray(physics._curve_positions.astype(np.int32))
            self._curve_blocks = self.cp.empty((physics._curve_positions.size, 3, 3))
        if self._host_positions.size:
            self._host_group = len(groups)
            groups.append(physics._local_dofs[self._host_positions])
        self._host_pattern = kept_pattern(physics.dofs, self.n_dofs, physics._local_dofs).with_groups(groups, free_mask)
        self.pattern = self._host_pattern.to_device()

    def _bind_factor_pattern(self) -> None:
        """Host CSR pattern of the factorised matrix and the slot of every contribution: the free FEM entries (periodic
        ties: s_i s_j onto the class roots), the moving band's dense block on its circle dofs, the border rows and
        columns. Without any of the last three it is the free FEM pattern itself."""
        physics, cp = self.physics, self.cp
        pattern, reduction, band = self._host_pattern, physics._reduction, physics.band
        self._fem_slots = self._fem_weights = self._band_slots = self._border_slots = None
        self._band_dofs = None
        if reduction is None and band is None and not self.n_border:
            self.indptr, self.indices = pattern.reduced_indptr, pattern.reduced_indices
            return
        n_free = int(physics._free.size)
        rows = np.repeat(np.arange(n_free, dtype=np.int64), np.diff(pattern.reduced_indptr))
        columns = pattern.reduced_indices.astype(np.int64)
        if reduction is not None:
            self._fem_weights = cp.asarray(reduction.sign[rows] * reduction.sign[columns])
            rows, columns = reduction.column[rows], reduction.column[columns]
        size = np.int64(self.size)
        keys = [rows * size + columns]
        if band is not None:   # no circle dof is held (_bind_held), no periodic condition beside a band
            circle = np.sort(np.concatenate((band.inner_dofs, band.outer_dofs)))
            circle_rows = np.searchsorted(physics._free, circle).astype(np.int64)
            keys.append((circle_rows[:, None] * size + circle_rows[None, :]).ravel())
            self._band_dofs = cp.asarray(circle.astype(np.int64))
            self._band_size = int(circle.size)
        if self.n_border:
            border_rows, border_columns = self._border_entries()[:2]
            keys.append(border_rows * size + border_columns)
        unique, slots = np.unique(np.concatenate(keys), return_inverse=True)
        slots = slots.reshape(-1).astype(np.int64)
        index = np.int32 if max(self.size, unique.size) < 2 ** 31 else np.int64
        self.indices = (unique % size).astype(index)
        self.indptr = np.concatenate(([0], np.cumsum(np.bincount(unique // size, minlength=self.size)))).astype(index)
        parts = np.split(slots, np.cumsum([part.size for part in keys])[:-1])
        self._fem_slots = cp.asarray(parts.pop(0))
        if band is not None:
            self._band_slots = cp.asarray(parts.pop(0))
        if self.n_border:
            self._border_slots = cp.asarray(parts.pop(0))

    def _border_entries(self) -> tuple:
        """(rows, columns, values per unit scale) of the conductor border (_with_border: -coupling, corner G)."""
        physics = self.physics
        rows, columns, values = [], [], []
        for k, conductor in enumerate(physics._bordered):
            coupling = physics._restrict(conductor.coupling[physics._free])
            nodes = np.flatnonzero(coupling).astype(np.int64)
            border = np.full(nodes.size, self.n_field + k, dtype=np.int64)
            corner = np.array([self.n_field + k], dtype=np.int64)
            rows += [nodes, border, corner]
            columns += [border, nodes, corner]
            values += [-coupling[nodes], -coupling[nodes], np.array([conductor.conductance])]
        return np.concatenate(rows), np.concatenate(columns), np.concatenate(values)

    def load_materials(self) -> None:
        """The material values of the physics' present build: element laws and curve tables, the constant operator data
        (linear elements, sigma mass), the conductor and coil columns."""
        physics, cp = self.physics, self.cp
        law = np.zeros((self.n_elements, LAW_VALUES))
        law[:, :2] = physics._nu
        if physics._linear_remanence is not None:
            law[:, 2:4] = physics._linear_remanence
        if physics._polarization is not None:
            law[:, 4] = physics._polarization
        table, table_start = curve_table(physics._curves)
        self._law = cp.asarray(law)
        self._code = cp.asarray(physics._curve_index.astype(np.int32))
        self._table, self._table_start = cp.asarray(table), cp.asarray(table_start)
        linear, mass = self._host_pattern.zeros(), self._host_pattern.zeros()
        self._host_pattern.add_element_terms([(linear, physics._linear_blocks), (mass, physics._mass_blocks)],
                                             physics._local_dofs)
        self._linear_data, self._mass_data = cp.asarray(linear), cp.asarray(mass)
        if self.n_border:
            self._couplings = cp.asarray(np.stack([conductor.coupling for conductor in physics._bordered]))
            self._conductances = np.array([conductor.conductance for conductor in physics._bordered])
            self._border_values = cp.asarray(self._border_entries()[2])
        self._circuit_coils = [coil for coil in physics.coils if coil.drive == 'circuit']
        if self._circuit_coils:
            self._circuit_loads = cp.asarray(np.stack([coil.load for coil in self._circuit_coils]))
        self._theta = None   # a rebuilt band has new blocks

    def _turn_band(self, theta) -> None:
        """Upload the band's dense block (its circle dofs ascending) at rotor angle theta."""
        band = self.physics.band
        if band is None or theta == self._theta:
            return
        values = band.matrix(theta).data
        if values.size != self._band_size ** 2:
            raise RuntimeError(f"moving band '{band.name}': {values.size} entries, expected a dense block on "
                               f'{self._band_size} circle dofs')
        self._band_values = self.cp.asarray(np.ascontiguousarray(values))
        self._band_block = self._band_values.reshape(self._band_size, self._band_size)
        self._theta = theta

    # --- evaluation ---------------------------------------------------------------
    def _element_args(self, values) -> tuple:
        return (np.int64(self.n_elements), values, self._dofs, self._curl, self._weights, self._code, self._law,
                self._table, self._table_start)

    def evaluate(self, values, border, scale) -> DeviceState:
        """B, H and the internal force at nodal A `values`: no tangent (the line search needs none)."""
        cp = self.cp
        force = cp.zeros(self.n_dofs)
        launch_items(self._kernels['curl_force'], self.n_elements, (*self._element_args(values), force))
        host_law = None
        if self._host_positions.size:
            host_law = self._host_law_terms(cp.asnumpy(values[self._host_nodes])[self._host_local])
            _scatter_kernel()(self._host_dofs, cp.asarray(host_law.force.ravel()), force)
        mass_term = self.pattern.product(self._mass_data, values)
        mass_term *= scale
        return DeviceState(self, values, border, force, mass_term, host_law)

    def _host_law_terms(self, local) -> HostLawTerms:
        """The Jiles-Atherton and magnet laws at the nodal values (h + m, 3) of their elements, as _constitutive."""
        physics, count = self.physics, self._n_hysteretic
        terms = HostLawTerms(np.empty((self._host_positions.size, 3)))
        if count:
            terms.mean_flux = np.einsum('hcn,hn->hc', self._mean_curl, local[:count])
            argument = terms.mean_flux
            if physics._hysteretic_remanence is not None:
                argument = argument - physics._hysteretic_remanence
            terms.hysteretic_field, slope, terms.trial = physics._ja.evaluate(argument)
            terms.hysteretic_tangent = clamped_tangent(slope)
            terms.force[:count] = np.einsum('hcn,hc,h->hn', self._mean_curl, terms.hysteretic_field,
                                            self._mean_measure)
        if self._host_positions.size > count:
            block = physics._magnet_block
            flux = np.einsum('mqcn,mn->mqc', block.operator, local[count:])
            terms.magnet_field, terms.magnet_tangent, density, terms.magnet_along = physics._magnet.evaluate(
                physics._magnet_rows, flux)
            terms.magnet_energy = np.einsum('mq,mq->m', block.weights, density)
            terms.force[count:] = np.einsum('mqcn,mqc->mn', block.operator,
                                            terms.magnet_field * block.weights[..., None])
        return terms

    def publish(self, state) -> _Evaluation:
        """Host _Evaluation (without tangents) of an accepted state: what the step's bookkeeping reads (one
        transfer)."""
        cp, physics, points = self.cp, self.physics, self.points
        packed = cp.empty((self.n_elements, 4 * points + 5))
        launch_items(self._kernels['curl_fields'], self.n_elements, (*self._element_args(state.values), packed))
        host = cp.asnumpy(packed)
        shape = (self.n_elements, points, 2)
        flux, field = (np.ascontiguousarray(part).reshape(shape)
                       for part in (host[:, :2 * points], host[:, 2 * points:4 * points]))
        energy = host[:, 4 * points].copy()
        mean_flux, mean_field = host[:, 4 * points + 1:4 * points + 3].copy(), host[:, 4 * points + 3:].copy()
        trial = along = None
        terms = state.host_law
        if terms is not None and terms.trial is not None:
            trial = terms.trial
            field[physics._hysteretic] = terms.hysteretic_field[:, None, :]
            mean_field[physics._hysteretic] = terms.hysteretic_field
        if terms is not None and terms.magnet_field is not None:
            positions, along = physics._magnet_positions, terms.magnet_along
            field[positions] = terms.magnet_field
            energy[positions] = terms.magnet_energy
            mean_field[positions] = (np.einsum('mq,mqc->mc', physics._magnet_block.weights, terms.magnet_field)
                                     / physics._measure[positions, None])
        return _Evaluation(flux, field, mean_flux, mean_field, energy, None, None, trial, cp.asnumpy(state.force),
                           magnet_along=along)

    # --- operator -----------------------------------------------------------------
    def tangent(self, state, scale):
        """Device data (full FEM pattern) of int Q^T D Q dV + scale M_sigma at `state`."""
        data = self._linear_data + scale * self._mass_data
        if self._curve_group is not None:
            count = self._curve_blocks.shape[0]
            launch_items(self._kernels['curve_blocks'], count,
                         (np.int64(count), self._curve_positions, *self._element_args(state.values)[1:],
                          self._curve_blocks))
            self.pattern.add(data, self._curve_group, self._curve_blocks)
        if self._host_group is not None:
            self.pattern.add(data, self._host_group, self.cp.asarray(self._host_law_blocks(state.host_law)))
        return data

    def _host_law_blocks(self, terms) -> np.ndarray:
        """(h + m, 3, 3) tangent blocks of the host-law elements, as _tangent_matrix."""
        from ...fem.magnetostatics import curl_tangent_blocks
        count = self._n_hysteretic
        blocks = np.empty((self._host_positions.size, 3, 3))
        if count:
            blocks[:count] = self._mean_measure[:, None, None] * np.einsum(
                'hci,hcd,hdj->hij', self._mean_curl, terms.hysteretic_tangent, self._mean_curl)
        if self._host_positions.size > count:
            blocks[count:] = curl_tangent_blocks([self.physics._magnet_block], [terms.magnet_tangent])[0]
        return blocks

    def factorize(self, data, scale) -> None:
        """Factorise the free block of the FEM data with the band block at the set angle and the conductor border
        (refreshed on the kept cuDSS plan; its first solve is the check)."""
        values = self.pattern.reduced_values(data)
        if self._fem_slots is not None:
            if self._fem_weights is not None:
                values = values * self._fem_weights
            total = self.cp.zeros(self.indices.size)
            _scatter_kernel()(self._fem_slots, values, total)
            if self._band_slots is not None:
                _scatter_kernel()(self._band_slots, self._band_values, total)
            if self._border_slots is not None:
                _scatter_kernel()(self._border_slots, scale * self._border_values, total)
            values = total
        self._factor_values = values
        self._factorize_values()

    # --- vectors --------------------------------------------------------------------
    def _restrict(self, vector):
        """The solve's field rows of a full vector (P^T r with periodic ties)."""
        rows = vector[self._free]
        if self._column is None:
            return rows
        reduced = self.cp.zeros(self.n_field)
        _scatter_kernel()(self._column, self._sign * rows, reduced)
        return reduced

    def _with_solution(self, values, solution):
        """Full A: the solution on the free dofs, the held values of `values`."""
        field = solution[:self.n_field]
        if self._column is not None:
            field = self._sign * field[self._column]
        full = values.copy()
        full[self._free] = field
        return full

    def _affine(self, state, constant, scale):
        """What the residual subtracts from force + mass term (_residual_norm): history and loads, the border and
        circuit columns (at the coils' present currents), minus the band's product."""
        cp = self.cp
        affine = constant
        if self.n_border:
            affine = affine + scale * (state.border @ self._couplings)
        if self._circuit_coils:
            currents = np.array([float(np.real(coil.circuit_current)) for coil in self._circuit_coils])
            affine = affine + cp.asarray(currents) @ self._circuit_loads
        if self._band_dofs is not None:
            affine = affine.copy() if affine is constant else affine
            affine[self._band_dofs] -= self._band_block @ state.values[self._band_dofs]
        return affine

    def _norm_terms(self, state, constant, scale):
        """Device (3 + 2 k,): the squared 2-norms of the residual rows, of the free force and of the free mass term, the
        border unknowns and coupling . A per bordered conductor."""
        from ...solvers.pcg import device_vector_dot
        cp, k = self.cp, self.n_border
        residual, force, mass = (cp.empty(self.n_dofs) for _ in range(3))
        _residual_kernel()(state.force, state.mass_term, self._affine(state, constant, scale), self._free_mask,
                           residual, force, mass)
        rows = residual if self._column is None else self._restrict(residual)
        terms = cp.empty(3 + 2 * k)
        for index, vector in enumerate((rows, force, mass)):
            device_vector_dot(vector, vector, terms[index])
        if k:
            terms[3:3 + k] = state.border
            for index in range(k):
                device_vector_dot(self._couplings[index], state.values, terms[3 + k + index])
        return terms

    def _norm(self, state, terms, scale, border_rhs, constant_floor) -> tuple:
        """(residual norm, rounding floor) from the host copy of _norm_terms, as _residual_norm."""
        k = self.n_border
        squares = float(terms[0])
        if k:
            border_rows = scale * (self._conductances * terms[3:3 + k] - terms[3 + k:]) - border_rhs
            squares += float(border_rows @ border_rows)
        physics, ja_field = self.physics, 0.0
        if self._n_hysteretic:
            ja_field = math.sqrt(max(float(np.einsum('hc,hc->h', flux, flux).max()) for flux in (
                state.host_law.mean_flux, physics._last_mean_B[physics._hysteretic]))) / MU0
        floor = FIELD_ROUNDING * (math.sqrt(float(terms[1])) + math.sqrt(float(terms[2])) + constant_floor
                                  + ja_field * physics._hysteretic_curl_norm)
        return math.sqrt(squares), floor

    # --- Newton loop ----------------------------------------------------------------
    def solve_field(self, time, dt, scale, history, load, theta, guess) -> tuple:
        """(host A, host border w, DeviceState) of the step to `time`: _solve_field's Newton loop with its residual-norm
        line search and stopping rules. One host read per iteration (the change of A, the full step's and, where not
        known from the last iteration, the start's residual norm), one per halving, besides the solve's and the host
        laws' own."""
        from ...solvers.pcg import device_vector_dot
        cp, physics = self.cp, self.physics
        mass_history = physics._mass @ history / dt
        border_rhs = physics._border_load(time, dt, history)
        free = physics._free
        constant_floor = float(np.linalg.norm(mass_history[free]) + np.linalg.norm(load[free])
                               + np.linalg.norm(border_rhs))
        constant = cp.asarray(mass_history + load)
        border_rows = cp.asarray(border_rhs)
        self._turn_band(theta)
        current = self.evaluate(cp.asarray(guess), cp.zeros(self.n_border), scale)
        known = None   # (norm, floor) of `current` from the search that accepted it
        change = math.inf
        for _ in range(physics.max_iterations):
            physics._newton_iterations += 1
            physics._device_newton_iterations += 1
            data = self.tangent(current, scale)
            self.factorize(data, scale)
            if physics.circuit is not None:
                physics.circuit.operator_changed()
            # J A_free - R0 on the free rows: the conductor, circuit and band terms are affine and cancel
            rhs = self._restrict(self.pattern.product(data, current.values * self._free_mask)
                                 - (current.force + current.mass_term - constant))
            if self.n_border:
                rhs = cp.concatenate((rhs, border_rows))
            solution = self._solve(rhs, time, dt)
            proposal = self.evaluate(self._with_solution(current.values, solution), solution[self.n_field:].copy(),
                                     scale)
            sizes = cp.empty(3)
            for index, vector in enumerate((proposal.values - current.values, proposal.values, current.values)):
                device_vector_dot(vector, vector, sizes[index])
            pieces = [sizes, self._norm_terms(proposal, constant, scale)]
            if known is None:   # at the circuit currents of this solve: they stay frozen through the search
                pieces.append(self._norm_terms(current, constant, scale))
            read = np.split(cp.asnumpy(cp.concatenate(pieces)), np.cumsum([piece.size for piece in pieces])[:-1])
            difference, proposal_size, current_size = (math.sqrt(float(value)) for value in read[0])
            change = difference / max(proposal_size, current_size, 1e-300)
            if change <= physics.tolerance:
                return self._accepted(proposal)
            if known is None:
                known = self._norm(current, read[2], scale, border_rhs, constant_floor)
            current_norm, current_floor = known
            if current_norm <= current_floor:   # solved to round-off (_solve_field)
                return self._accepted(proposal)
            step, trial = 1.0, proposal
            trial_norm, floor = self._norm(proposal, read[1], scale, border_rhs, constant_floor)
            while not (trial_norm <= (1.0 - RESIDUAL_DECREASE * step) * current_norm + floor or step <= MIN_STEP):
                step *= 0.5
                physics._line_search_steps += 1
                trial = self.evaluate(current.values + step * (proposal.values - current.values),
                                      current.border + step * (proposal.border - current.border), scale)
                trial_norm, floor = self._norm(trial, cp.asnumpy(self._norm_terms(trial, constant, scale)), scale,
                                               border_rhs, constant_floor)
            if trial_norm > current_norm + floor:
                raise RuntimeError(physics._no_decrease_text(time, current_norm, trial_norm))
            current = trial
            known = (trial_norm, floor) if physics.circuit is None else None   # the next solve sets new coil currents
        raise RuntimeError(physics._not_converged_text(time, change))

    def _accepted(self, state) -> tuple:
        return self.cp.asnumpy(state.values), self.cp.asnumpy(state.border), state
