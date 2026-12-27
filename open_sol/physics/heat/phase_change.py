"""Phase change (latent heat) numerics of heat: the smoothed liquid fraction, the per-cell enthalpy inversion (numpy /
cupy array form), and the fused kernels and work arrays of the enthalpy Newton of tensor grids (PhaseNewtonWork, driven
by HeatPhysics._solve_phase_change). Kernels are core.kernels twins: float64 per phase cell, window vectors in the
solve dtype; the numpy twins are the array form."""
import math

import numpy as np

from ...core.backend import cp, to_host
from ...core.fv_diffusion_fused import launch_shape
from ...core.kernels import real_raw_twin, twin

ENTHALPY_INVERSION_ITERATIONS = 80   # safeguarded Newton per cell (bisection alone gains 2^-80 of L / cp)
ENTHALPY_INVERSION_STEP = 1e-13      # an inversion ends once its step is at most this x dT
_BLOCK = 256                 # threads per block of the reducing kernels (their __shared__ arrays have this size)
_MAX_PARTIAL_BLOCKS = 1024   # blocks (= partial results) of a reduction, summed by one further block


def phase_fraction(temperature, centre, width, xp) -> tuple:
    """(liquid fraction alpha, d alpha / dT [1/K]) of the smoothed phase change: alpha = 3 s^2 - 2 s^3 with
    s = clip((T - T_pc) / dT + 1/2, 0, 1) (0 below T_pc - dT / 2, 1 above T_pc + dT / 2, C1 at both ends)."""
    s = xp.clip((temperature - centre) / width + 0.5, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s), 6.0 * s * (1.0 - s) / width


def invert_phase_enthalpy(target, start_temperature, start_fraction, cp, latent, centre, width, guess, xp):
    """Per cell the T with cp (T - T_n) + L (alpha(T) - alpha_n) = target [J/kg] (T_n = start_temperature): Newton
    safeguarded by the bracket the bounds 0 <= alpha <= 1 give (the function is increasing: slope >= cp > 0). Array
    form: every cell iterates until the last one settles (one host read per step on cupy, so the gpu runs
    heat_phase_trial_cells, whose cells stop one by one); it is that kernel's numpy twin and the inversion of the
    element-mesh solvers (solver_fem)."""
    low = start_temperature + (target - latent * (1.0 - start_fraction)) / cp
    high = start_temperature + (target + latent * start_fraction) / cp
    temperature = xp.clip(guess, low, high)
    for _ in range(ENTHALPY_INVERSION_ITERATIONS):
        fraction, slope = phase_fraction(temperature, centre, width, xp)
        residual = cp * (temperature - start_temperature) + latent * (fraction - start_fraction) - target
        low = xp.where(residual <= 0.0, temperature, low)
        high = xp.where(residual >= 0.0, temperature, high)
        newton = temperature - residual / (cp + latent * slope)
        updated = xp.where((newton >= low) & (newton <= high), newton, 0.5 * (low + high))
        moved = float(xp.max(xp.abs(updated - temperature) / width))
        temperature = updated
        if moved <= ENTHALPY_INVERSION_STEP:
            break
    return temperature


# Notation: T_n / alpha_n the step start, T_k the Newton iterate, H the enthalpy per kg relative to the step start,
# mass = rho V [kg]. Comparisons are written so that a NaN stays a NaN (never clipped, never lost in a maximum).
_SOURCE = r"""
__device__ __forceinline__ double phase_unit(double temperature, double centre, double width)
{   // s = clip((T - T_pc) / dT + 1/2, 0, 1)
    const double s = (temperature - centre) / width + 0.5;
    return s < 0.0 ? 0.0 : (s > 1.0 ? 1.0 : s);
}

__device__ __forceinline__ double liquid_fraction(double s) { return s * s * (3.0 - 2.0 * s); }

__device__ __forceinline__ double fraction_slope(double s, double width) { return 6.0 * s * (1.0 - s) / width; }

__device__ __forceinline__ double larger(double a, double b) { return (b > a || b != b) ? b : a; }

// the largest value of a 256-thread block, returned to thread 0
__device__ double block_max(double value)
{
    __shared__ double partial[256];
    partial[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            partial[threadIdx.x] = larger(partial[threadIdx.x], partial[threadIdx.x + stride]);
        __syncthreads();
    }
    return partial[0];
}

// the sum over a 256-thread block, returned to thread 0
__device__ double block_sum(double value)
{
    __shared__ double partial[256];
    partial[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    return partial[0];
}

#define GRID_STRIDE(index, count) \
    long long index = blockIdx.x * (long long)blockDim.x + threadIdx.x; index < count; \
    index += (long long)blockDim.x * gridDim.x

// step start of the phase cells: T_n, alpha_n, cp, rho V and rho cp V / dt in the arithmetic of
// HeatPhysics._capacity_over_dt; *invalid = 1 where rho or cp is not > 0
extern "C" __global__ void heat_phase_start(
    const real_t* unknown, const real_t* cell_volume, const float* density, const float* specific_heat,
    const long long* cells, const long long* grid_cells, const double* centre, const double* width,
    double* start_temperature, double* start_fraction, double* temperature, double* heat_capacity, double* mass,
    real_t* base_capacity, int* invalid, double reference_temperature, double time_step, int n_cells)
{
    for (GRID_STRIDE(n, n_cells)) {
        const long long cell = cells[n];
        const float rho = density[grid_cells[n]];
        const float c_p = specific_heat[grid_cells[n]];
        if (!(rho > 0.0f && c_p > 0.0f)) *invalid = 1;
        const double start = (double)unknown[cell] + reference_temperature;
        start_temperature[n] = start;
        temperature[n] = start;
        start_fraction[n] = liquid_fraction(phase_unit(start, centre[n], width[n]));
        heat_capacity[n] = (double)c_p;
        mass[n] = (double)rho * (double)cell_volume[cell];
        base_capacity[n] = (real_t)rho * (real_t)c_p * cell_volume[cell] / (real_t)time_step;
    }
}

// linearisation at T_k: H, H', the latent capacity rho V L alpha' [J/K], C / dt [W/K], the drive -rho V H / dt [W] and
// its change since the last iterate; the previous unknown of the phase rows becomes T_k - T0
extern "C" __global__ void heat_phase_linearise(
    real_t* previous, const long long* cells, const double* temperature, const double* start_temperature,
    const double* start_fraction, const double* heat_capacity, const double* latent, const double* centre,
    const double* width, const double* mass, const real_t* base_capacity, double* enthalpy, double* enthalpy_slope,
    double* latent_capacity, real_t* capacity, real_t* drive, real_t* drive_change, double reference_temperature,
    double time_step, int n_cells)
{
    for (GRID_STRIDE(n, n_cells)) {
        const double s = phase_unit(temperature[n], centre[n], width[n]);
        const double slope = fraction_slope(s, width[n]);
        const double change = heat_capacity[n] * (temperature[n] - start_temperature[n])
                              + latent[n] * (liquid_fraction(s) - start_fraction[n]);
        const double latent_part = mass[n] * latent[n] * slope;
        const real_t updated = (real_t)(-(mass[n] / time_step) * change);
        enthalpy[n] = change;
        enthalpy_slope[n] = heat_capacity[n] + latent[n] * slope;
        latent_capacity[n] = latent_part;
        capacity[n] = base_capacity[n] + (real_t)(latent_part / time_step);
        drive_change[n] = updated - drive[n];
        drive[n] = updated;
        previous[cells[n]] = (real_t)(temperature[n] - reference_temperature);
    }
}

// Newton direction of H on the phase cells: H'(T_k) (T_solved - T_k)
extern "C" __global__ void heat_phase_enthalpy_step(
    const real_t* solution, const long long* cells, const double* temperature, const double* enthalpy_slope,
    double* enthalpy_step, double reference_temperature, int n_cells)
{
    for (GRID_STRIDE(n, n_cells))
        enthalpy_step[n] = enthalpy_slope[n]
                           * (((double)solution[cells[n]] + reference_temperature) - temperature[n]);
}

// line-search trial of the phase cells: T with H(T) = H_k + scale x step (safeguarded Newton, the rules of
// phase_change.invert_phase_enthalpy, each cell stopping by itself), written over the linear trial value; the
// residual correction rho V (H(T) - H_lin(T)) / dt; per block the largest |T - T_k| / dT
extern "C" __global__ void heat_phase_trial_cells(
    real_t* trial, real_t* shifted, real_t* correction, const long long* cells, const double* start_temperature,
    const double* start_fraction, const double* temperature, const double* heat_capacity, const double* latent,
    const double* centre, const double* width, const double* mass, const double* enthalpy,
    const double* enthalpy_slope, const double* enthalpy_step, double* recovered, double* partials,
    double step_scale, double reference_temperature, double time_step, double inversion_step, int inversion_limit,
    int n_cells)
{
    double largest = 0.0;
    for (GRID_STRIDE(n, n_cells)) {
        const long long cell = cells[n];
        const double start = start_temperature[n];
        const double alpha_start = start_fraction[n];
        const double c_p = heat_capacity[n];
        const double heat = latent[n];
        const double interval = width[n];
        const double target = enthalpy[n] + step_scale * enthalpy_step[n];
        double low = start + (target - heat * (1.0 - alpha_start)) / c_p;
        double high = start + (target + heat * alpha_start) / c_p;
        double current = (double)trial[cell] + reference_temperature;
        current = current < low ? low : current;
        current = current > high ? high : current;
        for (int step = 0; step < inversion_limit; ++step) {
            const double s = phase_unit(current, centre[n], interval);
            const double residual = c_p * (current - start) + heat * (liquid_fraction(s) - alpha_start) - target;
            if (residual <= 0.0) low = current;
            if (residual >= 0.0) high = current;
            const double newton = current - residual / (c_p + heat * fraction_slope(s, interval));
            const double updated = (newton >= low && newton <= high) ? newton : 0.5 * (low + high);
            const double moved = fabs(updated - current) / interval;
            current = updated;
            if (moved <= inversion_step) break;
        }
        recovered[n] = current;
        const real_t value = (real_t)(current - reference_temperature);
        trial[cell] = value;
        shifted[cell] = value;   // a free cell: no held value to subtract
        largest = larger(largest, fabs(current - temperature[n]) / interval);
        const double alpha = liquid_fraction(phase_unit(current, centre[n], interval));
        const double exact = c_p * (current - start) + heat * (alpha - alpha_start);
        const double linearised = enthalpy[n] + enthalpy_slope[n] * (current - temperature[n]);
        correction[cell] = (real_t)((mass[n] / time_step) * (exact - linearised));
    }
    largest = block_max(largest);
    if (threadIdx.x == 0) partials[blockIdx.x] = largest;
}

// per block the sum of squares of A values - rhs (+ correction)
extern "C" __global__ void heat_phase_residual(
    const real_t* data, const int* indptr, const int* indices, const real_t* values, const real_t* rhs,
    const real_t* correction, double* partials, int corrected, int n_rows)
{
    double sum = 0.0;
    for (GRID_STRIDE(row, n_rows)) {
        real_t product = 0;
        const int stop = indptr[row + 1];
        for (int position = indptr[row]; position < stop; ++position)
            product += data[position] * values[indices[position]];
        real_t residual = product - rhs[row];
        if (corrected) residual += correction[row];
        sum += (double)residual * (double)residual;
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

// the same of a residual vector A values - rhs given by the caller
extern "C" __global__ void heat_phase_residual_norm(
    const real_t* residual_vector, const real_t* correction, double* partials, int corrected, int n_rows)
{
    double sum = 0.0;
    for (GRID_STRIDE(row, n_rows)) {
        real_t residual = residual_vector[row];
        if (corrected) residual += correction[row];
        sum += (double)residual * (double)residual;
    }
    sum = block_sum(sum);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

// one block: the partial results in index order (n_max = 0: no maximum written)
extern "C" __global__ void heat_phase_reduce(
    const double* partial_max, const double* partial_sum, double* result_max, double* result_sum, int n_max,
    int n_sum)
{
    double largest = 0.0;
    for (int n = threadIdx.x; n < n_max; n += blockDim.x) largest = larger(largest, partial_max[n]);
    largest = block_max(largest);
    double sum = 0.0;
    for (int n = threadIdx.x; n < n_sum; n += blockDim.x) sum += partial_sum[n];
    sum = block_sum(sum);
    if (threadIdx.x == 0) {
        if (n_max > 0) *result_max = largest;
        *result_sum = sum;
    }
}
"""


# numpy twins (same arguments, outputs written in place): the array form of the enthalpy Newton. A reduction leaves its
# result in partials[0] (PhaseNewtonWork allocates one partial on the host).
def _start_host(unknown, cell_volume, density, specific_heat, cells, grid_cells, centre, width, start_temperature,
                start_fraction, temperature, heat_capacity, mass, base_capacity, invalid, reference_temperature,
                time_step, n_cells):
    dtype = unknown.dtype
    rho, c_p = density[grid_cells], specific_heat[grid_cells]
    if not np.all((rho > 0.0) & (c_p > 0.0)):
        invalid[0] = 1
    start_temperature[...] = unknown[cells].astype(np.float64) + reference_temperature
    temperature[...] = start_temperature
    start_fraction[...] = phase_fraction(start_temperature, centre, width, np)[0]
    heat_capacity[...] = c_p
    mass[...] = rho.astype(np.float64) * cell_volume[cells].astype(np.float64)
    base_capacity[...] = rho.astype(dtype) * c_p.astype(dtype) * cell_volume[cells] / dtype.type(time_step)


def _linearise_host(previous, cells, temperature, start_temperature, start_fraction, heat_capacity, latent, centre,
                    width, mass, base_capacity, enthalpy, enthalpy_slope, latent_capacity, capacity, drive,
                    drive_change, reference_temperature, time_step, n_cells):
    dtype = previous.dtype
    fraction, slope = phase_fraction(temperature, centre, width, np)
    enthalpy[...] = heat_capacity * (temperature - start_temperature) + latent * (fraction - start_fraction)
    enthalpy_slope[...] = heat_capacity + latent * slope
    latent_capacity[...] = mass * latent * slope
    capacity[...] = base_capacity + (latent_capacity / time_step).astype(dtype)
    updated = (-(mass / time_step) * enthalpy).astype(dtype)
    drive_change[...] = updated - drive
    drive[...] = updated
    previous[cells] = (temperature - reference_temperature).astype(dtype)


def _enthalpy_step_host(solution, cells, temperature, enthalpy_slope, enthalpy_step, reference_temperature, n_cells):
    enthalpy_step[...] = enthalpy_slope * (solution[cells].astype(np.float64) + reference_temperature - temperature)


def _trial_cells_host(trial, shifted, correction, cells, start_temperature, start_fraction, temperature,
                      heat_capacity, latent, centre, width, mass, enthalpy, enthalpy_slope, enthalpy_step, recovered,
                      partials, step_scale, reference_temperature, time_step, inversion_step, inversion_limit, n_cells):
    dtype = trial.dtype
    recovered[...] = invert_phase_enthalpy(
        enthalpy + step_scale * enthalpy_step, start_temperature, start_fraction, heat_capacity, latent, centre, width,
        trial[cells].astype(np.float64) + reference_temperature, np)
    value = (recovered - reference_temperature).astype(dtype)
    trial[cells] = value
    shifted[cells] = value
    partials[0] = np.max(np.abs(recovered - temperature) / width)
    fraction, _ = phase_fraction(recovered, centre, width, np)
    exact = heat_capacity * (recovered - start_temperature) + latent * (fraction - start_fraction)
    linearised = enthalpy + enthalpy_slope * (recovered - temperature)
    correction[cells] = (mass / time_step * (exact - linearised)).astype(dtype)


def _residual_host(data, indptr, indices, values, rhs, correction, partials, corrected, n_rows):
    import scipy.sparse
    n_rows = int(n_rows)
    operator = scipy.sparse.csr_matrix((data, indices, indptr), shape=(n_rows, n_rows))
    _residual_norm_host(operator @ values - rhs, correction, partials, corrected, n_rows)


def _residual_norm_host(residual, correction, partials, corrected, n_rows):
    if int(corrected):
        residual = residual + correction
    residual = residual.astype(np.float64, copy=False)
    partials[0] = residual.dot(residual)


def _reduce_host(partial_max, partial_sum, result_max, result_sum, n_max, n_sum):
    if int(n_max):
        result_max[0] = partial_max[0]
    result_sum[0] = partial_sum[0]


def _direction_host(solution, iterate, fixed_values, direction, shifted):
    np.subtract(solution, iterate, out=direction)
    np.subtract(iterate, fixed_values, out=shifted)


def _trial_vector_host(iterate, direction, fixed_values, step_scale, trial, shifted):
    np.multiply(direction, step_scale, out=trial)
    trial += iterate
    np.subtract(trial, fixed_values, out=shifted)


phase_start = real_raw_twin('heat.phase_start', _SOURCE, 'heat_phase_start', _start_host)
phase_linearise = real_raw_twin('heat.phase_linearise', _SOURCE, 'heat_phase_linearise', _linearise_host)
phase_enthalpy_step = real_raw_twin('heat.phase_enthalpy_step', _SOURCE, 'heat_phase_enthalpy_step',
                                    _enthalpy_step_host)
phase_trial_cells = real_raw_twin('heat.phase_trial_cells', _SOURCE, 'heat_phase_trial_cells', _trial_cells_host)
phase_residual = real_raw_twin('heat.phase_residual', _SOURCE, 'heat_phase_residual', _residual_host)
phase_residual_norm = real_raw_twin('heat.phase_residual_norm', _SOURCE, 'heat_phase_residual_norm',
                                    _residual_norm_host)
phase_reduce = real_raw_twin('heat.phase_reduce', _SOURCE, 'heat_phase_reduce', _reduce_host)

# after a solve: the Newton direction of the window, and the iterate as the eliminated unknown (u - u_held)
phase_direction = twin('heat.phase_direction', cp.ElementwiseKernel(
    'T solution, T iterate, T fixed_values', 'T direction, T shifted',
    'direction = solution - iterate; shifted = iterate - fixed_values;',
    'heat_phase_direction'), _direction_host)

# the linear trial u_k + scale x direction, and it as the eliminated unknown
phase_trial_vector = twin('heat.phase_trial_vector', cp.ElementwiseKernel(
    'T iterate, T direction, T fixed_values, T step_scale', 'T trial, T shifted',
    'trial = iterate + step_scale * direction; shifted = trial - fixed_values;',
    'heat_phase_trial_vector'), _trial_vector_host)


class PhaseNewtonWork:
    """The free phase cells of a transient tensor-grid heat system and every array of its enthalpy Newton
    (HeatPhysics._solve_phase_change), kept across steps until the free phase cells change. Per phase cell: float64 (the
    system's dtype for what goes into the system); window vectors (flat, system dtype): `previous` (u of the last time
    level, T_k - T0 on the phase cells), `iterate`, `direction`, `shifted` (the unknown minus the held values),
    `correction` (0 off the phase cells). No method but start (one read) and read_trial (one read) syncs."""

    def __init__(self, phase, free, window_shape, dtype, xp):
        """phase: HeatPhysics._phase; free: bool per phase cell (not held), at least one True."""
        self.free = free
        self.assembly = None   # DiffusionSystem.n_assemblies the free mask was last compared at (the owner sets it)
        selected = xp.flatnonzero(free)
        everywhere = int(selected.size) == int(free.size)   # then the feature's own arrays serve, no copies

        def taken(values):
            return values if everywhere else values[selected]
        self.cells = taken(phase['cells']).astype(np.int64, copy=False)
        self.grid_cells = taken(phase['grid_cells']).astype(np.int64, copy=False)
        self.centre, self.width, self.latent = (taken(phase[key]) for key in ('centre', 'width', 'latent'))
        count = int(self.cells.size)
        for name in ('start_temperature', 'start_fraction', 'temperature', 'recovered', 'heat_capacity', 'mass',
                     'enthalpy', 'enthalpy_slope', 'enthalpy_step', 'latent_capacity'):
            setattr(self, name, xp.empty(count, dtype=np.float64))
        for name in ('base_capacity', 'capacity', 'drive_change'):
            setattr(self, name, xp.empty(count, dtype=dtype))
        self.drive = xp.zeros(count, dtype=dtype)   # always what extra_rhs of the system holds for these cells
        n_window = math.prod(window_shape)
        for name in ('previous', 'iterate', 'direction', 'shifted'):
            setattr(self, name, xp.empty(n_window, dtype=dtype))
        self.correction = xp.zeros(n_window, dtype=dtype)
        self.previous2d = self.previous.reshape(window_shape)
        on_host = isinstance(free, np.ndarray)
        self._n_max, self._n_sum = (1 if on_host else min(_MAX_PARTIAL_BLOCKS, -(-size // _BLOCK))
                                    for size in (count, n_window))
        self._partial_max = xp.empty(self._n_max, dtype=np.float64)
        self._partial_sum = xp.empty(self._n_sum, dtype=np.float64)
        self._results = xp.zeros(3, dtype=np.float64)   # largest change / dT, |F(trial)|^2, |F(T_k)|^2
        self._change, self._trial_norm, self._start_norm = (self._results[slot:slot + 1] for slot in range(3))
        self._invalid = xp.zeros(1, dtype=np.int32)
        self._xp = xp
        self._dtype = dtype
        self._count, self._n_rows = np.int32(count), np.int32(n_window)
        self._cell_launch = launch_shape(count)
        self._reference = self._time_step = None   # T0 [K], dt [s] of the step (start)

    def start(self, unknown, cell_volume, density, specific_heat, reference_temperature, time_step) -> bool:
        """Bind a step from the unknown u^n (T_k = T_n); False when a phase cell lacks rho > 0 or cp > 0 (one read)."""
        self._reference, self._time_step = np.float64(reference_temperature), np.float64(time_step)
        self._xp.copyto(self.iterate, unknown)
        self._xp.copyto(self.previous, unknown)
        self._invalid.fill(0)
        phase_start(*self._cell_launch, (
            unknown, cell_volume.reshape(-1), density.reshape(-1), specific_heat.reshape(-1), self.cells,
            self.grid_cells, self.centre, self.width, self.start_temperature, self.start_fraction, self.temperature,
            self.heat_capacity, self.mass, self.base_capacity, self._invalid, self._reference, self._time_step,
            self._count))
        return not int(to_host(self._invalid)[0])

    def linearise(self) -> None:
        """H, H', capacity, drive and drive_change at T_k; T_k - T0 into `previous`."""
        phase_linearise(*self._cell_launch, (
            self.previous, self.cells, self.temperature, self.start_temperature, self.start_fraction,
            self.heat_capacity, self.latent, self.centre, self.width, self.mass, self.base_capacity, self.enthalpy,
            self.enthalpy_slope, self.latent_capacity, self.capacity, self.drive, self.drive_change, self._reference,
            self._time_step, self._count))

    def direct(self, solution, fixed_values) -> None:
        """The Newton direction from the solved unknown; `shifted` = the iterate minus the held values."""
        phase_enthalpy_step(*self._cell_launch, (
            solution, self.cells, self.temperature, self.enthalpy_slope, self.enthalpy_step, self._reference,
            self._count))
        phase_direction(solution, self.iterate, fixed_values, self.direction, self.shifted)

    def trial(self, step_scale, unknown, fixed_values) -> None:
        """Write the trial at step_scale over `unknown` (and `shifted`), its recovered T, change and correction."""
        phase_trial_vector(self.iterate, self.direction, fixed_values, self._dtype(step_scale), unknown, self.shifted)
        phase_trial_cells((self._n_max,), (_BLOCK,), (
            unknown, self.shifted, self.correction, self.cells, self.start_temperature, self.start_fraction,
            self.temperature, self.heat_capacity, self.latent, self.centre, self.width, self.mass, self.enthalpy,
            self.enthalpy_slope, self.enthalpy_step, self.recovered, self._partial_max, np.float64(step_scale),
            self._reference, self._time_step, np.float64(ENTHALPY_INVERSION_STEP),
            np.int32(ENTHALPY_INVERSION_ITERATIONS), self._count))

    def residual(self, operator, rhs, corrected) -> None:
        """Partial sums of |A shifted - rhs (+ correction)|^2 for a CSR operator of the backend."""
        phase_residual((self._n_sum,), (_BLOCK,), (
            operator.data, operator.indptr, operator.indices, self.shifted, rhs, self.correction, self._partial_sum,
            np.int32(corrected), self._n_rows))

    def residual_vector(self, residual, corrected) -> None:
        """residual() of a flat vector A shifted - rhs the caller computed."""
        if residual.dtype != self._dtype or not residual.flags.c_contiguous or residual.size != int(self._n_rows):
            raise ValueError(f'phase change: the linear residual must be a flat {np.dtype(self._dtype).name} vector of '
                             f'{int(self._n_rows)} values, got {residual.dtype} {residual.shape}')
        phase_residual_norm((self._n_sum,), (_BLOCK,), (
            residual, self.correction, self._partial_sum, np.int32(corrected), self._n_rows))

    def store_start_norm(self) -> None:
        """Keep the last partial sums as |F(T_k)|^2 on the device (read_trial returns it with the trial's values)."""
        self._reduce(0, self._start_norm)

    def read_trial(self) -> tuple:
        """(largest |T - T_k| / dT, |F(trial)|, |F(T_k)|) of the last trial and residual: the one read of a trial."""
        self._reduce(self._n_max, self._trial_norm)
        change, squared, start_squared = to_host(self._results)
        return float(change), math.sqrt(float(squared)), math.sqrt(float(start_squared))

    def _reduce(self, n_max, result_sum) -> None:
        phase_reduce((1,), (_BLOCK,), (self._partial_max, self._partial_sum, self._change, result_sum,
                                       np.int32(n_max), np.int32(self._n_sum)))

    def accept(self, unknown) -> None:
        """The last trial becomes the iterate."""
        self._xp.copyto(self.iterate, unknown)
        self.temperature, self.recovered = self.recovered, self.temperature
