"""DeviceLinearDynamics: the integrator of structural_dynamics on the GPU (gpu backend with a cuDSS 'linear' factor;
DynamicSolid._steps_on_device chooses it), the same scheme and formulas as LinearDynamics with the state u, v, a, the
loads, the products, the solve and the update in device memory, and ProbeRowTable, the buffered dof values its point
probes are evaluated from.

One step: fused predictor launch (the weighted a, u, v the matrices multiply), the CSR products (solvers.pcg
kernels), one launch for the free right-hand side, the cuDSS solve, one launch that corrects u and rewrites a, v in
place; with damping the midpoint velocity, its products and one dot into the dissipated energy. No host read per step:

- loads: a load vector is uploaded only when the caller passes a new one; loads of time functions are
  base + sum_j w_j L_j on the device (set_load_columns: L_j the load of a unit value, w_j its change since the base);
- held values: uploaded when they changed;
- a non-finite correction leaves the number of its step in a device counter, read every CHECK_STEPS steps and before
  every host read of the state (check_finite: ValueError with the time of the first bad step);
- u, v, a, load and dissipated are read through host properties: one download each, kept until the next step, so the
  reactions and start of LinearDynamics work on them unchanged.

A runtime whose 'auto' back end fell back to host SuperLU (a refused operator; the runtime warns) keeps the device
products and takes the free rows through the host for the solve. float64 throughout; dof indices int32."""
import functools
import time

import numpy as np

from ...core.backend import cp
from .structural_dynamics import LinearDynamics

CHECK_STEPS = 64          # steps between two reads of the non-finite flag
MAX_LOAD_COLUMNS = 8      # time-dependent load components kept as device columns; more: assembled on the host per step
PROBE_TABLE_ROWS = 256    # probe rows held on the device between two evaluations
_NO_BAD_STEP = 2 ** 31 - 1
_BLOCK_THREADS = 256
_FREE_NONE = -1           # slot of a dof in no equation (3D: off the solid)
_HELD_FIRST = 2           # slot of the held dof k: -(k + _HELD_FIRST)

# slot[i] >= 0: the free row of dof i, -1: no equation, <= -2: held, prescribed[-slot - 2]. One thread per dof.
_SOURCE = r'''
#define DOF_INDEX const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;

// the held-value predictor of the step and the weighted a + alpha_M v (M), u + beta_K v (K) and v (V)
extern "C" __global__ void solid_predictor(
    const double* u, const double* v, const double* a, const double* prescribed, const int* slot, double* x_mass,
    double* x_stiffness, double* x_viscous, const double dt, const double c0, const double c1, const double c2,
    const double alpha_m, const double alpha_f, const double gamma, const double rayleigh_alpha,
    const double rayleigh_beta, const int viscous, const int n)
{
    DOF_INDEX
    const double u0 = u[i], v0 = v[i], a0 = a[i];
    const double u1 = slot[i] <= -2 ? prescribed[-slot[i] - 2] : u0;
    const double a1 = c0 * (u1 - u0) - c1 * v0 - c2 * a0;
    const double v1 = v0 + dt * ((1.0 - gamma) * a0 + gamma * a1);
    const double weighted_v = (1.0 - alpha_f) * v1 + alpha_f * v0;
    x_mass[i] = (1.0 - alpha_m) * a1 + alpha_m * a0 + rayleigh_alpha * weighted_v;
    x_stiffness[i] = (1.0 - alpha_f) * u1 + alpha_f * u0 + rayleigh_beta * weighted_v;
    if (viscous) x_viscous[i] = weighted_v;
}

// rhs[free row] = (1 - alpha_f) f1 + alpha_f f0 - M x_mass - K x_stiffness - V x_viscous
extern "C" __global__ void solid_right_hand_side(
    const double* load0, const double* load1, const double* mass_product, const double* stiffness_product,
    const double* viscous_product, const int* slot, double* rhs, const double alpha_f, const int viscous, const int n)
{
    DOF_INDEX
    if (slot[i] < 0) return;
    double value = (1.0 - alpha_f) * load1[i] + alpha_f * load0[i] - mass_product[i] - stiffness_product[i];
    if (viscous) value -= viscous_product[i];
    rhs[slot[i]] = value;
}

// u, a, v at the end of the step in place; middle = (v0 + v1) / 2 when damped; the first step with a non-finite value
extern "C" __global__ void solid_update(
    double* u, double* v, double* a, const double* prescribed, const double* correction, const int* slot,
    double* middle, int* first_bad, const double dt, const double c0, const double c1, const double c2,
    const double gamma, const int damped, const int step, const int n)
{
    DOF_INDEX
    const double u0 = u[i], v0 = v[i], a0 = a[i];
    double u1 = slot[i] <= -2 ? prescribed[-slot[i] - 2] : u0;
    if (slot[i] >= 0) {
        const double change = correction[slot[i]];
        if (!isfinite(change)) atomicMin(first_bad, step);
        u1 += change;
    }
    const double a1 = c0 * (u1 - u0) - c1 * v0 - c2 * a0;
    const double v1 = v0 + dt * ((1.0 - gamma) * a0 + gamma * a1);
    u[i] = u1;
    v[i] = v1;
    a[i] = a1;
    if (damped) middle[i] = 0.5 * (v0 + v1);
}

// C middle = alpha_M M middle + beta_K K middle + V middle (a term that is off is not read)
extern "C" __global__ void solid_damping(
    const double* mass_product, const double* stiffness_product, const double* viscous_product, double* force,
    const double rayleigh_alpha, const double rayleigh_beta, const int viscous, const int n)
{
    DOF_INDEX
    double value = 0.0;
    if (rayleigh_alpha != 0.0) value += rayleigh_alpha * mass_product[i];
    if (rayleigh_beta != 0.0) value += rayleigh_beta * stiffness_product[i];
    if (viscous) value += viscous_product[i];
    force[i] = value;
}

// load = base + sum over the columns (n_columns, n) of weights[j] column_j
extern "C" __global__ void solid_load(
    const double* base, const double* columns, const double* weights, double* load, const int n_columns, const int n)
{
    DOF_INDEX
    double value = base[i];
    for (int j = 0; j < n_columns; ++j) value += weights[j] * columns[(long long)j * n + i];
    load[i] = value;
}

// row of the probe table: the entries of u, then of v, then of a
extern "C" __global__ void solid_probe_row(
    const double* u, const double* v, const double* a, const int* entries, double* rows, const int row, const int n_u,
    const int n_v, const int n)
{
    DOF_INDEX
    const double* source = i < n_u ? u : (i < n_u + n_v ? v : a);
    rows[(long long)row * n + i] = source[entries[i]];
}
'''


@functools.cache
def _kernels() -> dict:
    """{name: gpu function} of _SOURCE, compiled at the first use."""
    module = cp.RawModule(code=_SOURCE)
    return {name: module.get_function(f'solid_{name}')
            for name in ('predictor', 'right_hand_side', 'update', 'damping', 'load', 'probe_row')}


def _launch(name, count, args) -> None:
    """One thread per item over `count` items."""
    _kernels()[name]((max(1, -(-int(count) // _BLOCK_THREADS)),), (_BLOCK_THREADS,), args)


def _host_state(name):
    """Property of a device state vector: reading downloads it (after check_finite; kept until the next step), writing
    gives its host value (LinearDynamics.start), uploaded by _place."""
    def read(self):
        if name not in self._host:
            self.check_finite()
            self._host[name] = cp.asnumpy(self._state[name])
            self.n_host_reads += 1
        return self._host[name]

    def write(self, value):
        self._host[name] = value
    return property(read, write)


class DeviceLinearDynamics(LinearDynamics):
    """LinearDynamics with its state and steps on the device (module header). step() takes load None (unchanged), a
    host vector (a new base) or weights of the load columns, held_values None (unchanged); the caller marks nothing:
    whatever it reads through u, v, a, load belongs to the last step."""

    on_device = True
    u = _host_state('u')
    v = _host_state('v')
    a = _host_state('a')
    load = _host_state('load')

    def __init__(self, settings, label):
        self._host = {}            # name -> host copy of the present state vector
        self._state = {}           # 'u', 'v', 'a', 'load' -> device vector (n,)
        self._energy = None        # 0-d device: dissipated energy [J] since the start
        self._dissipated_host = 0.0
        self._products = None      # {'mass', 'stiffness', 'viscous': DeviceCsrProduct or None}
        self._load_base = None     # device load vector the columns add to
        self._load_buffers = [None, None]   # targets of base + columns, alternating (f0 and f1 are both read)
        self._load_columns = None  # (device (k, n), last weights host (k,) or None)
        self._held_values = None   # host copy of the uploaded prescribed values
        self.column_assembly = None   # identity of the stiffness the columns were assembled on (the caller sets it)
        self._first_bad = None     # device int32 (1,): number (in _unchecked) of the first non-finite step
        self._unchecked = []       # end times of the steps since the last check_finite
        self.n_load_uploads = 0
        self.n_host_reads = 0      # downloads of the state (vectors, energies, probe tables)
        super().__init__(settings, label)

    # ---- operators and state ----
    def set_operators(self, operators, runtime) -> None:
        """LinearDynamics.set_operators, the matrices and the dof slots uploaded."""
        from cupyx.scipy.sparse import csr_matrix

        from ...solvers.cudss_factor import canonical_csr
        from ...solvers.pcg import DeviceCsrProduct
        super().set_operators(operators, runtime)
        n = operators.n
        self._products = None   # the old copies go before the new ones come

        def product(matrix):
            return None if matrix is None else DeviceCsrProduct(csr_matrix(canonical_csr(matrix, np.float64)))
        # booked (estimate): M, K, V in full storage, float64 + int32, with one output vector each
        self._products = {'mass': product(operators.mass), 'stiffness': product(operators.stiffness),
                          'viscous': product(operators.viscous)}
        slot = np.full(n, _FREE_NONE, dtype=np.int32)
        slot[operators.free] = np.arange(operators.free.size, dtype=np.int32)
        slot[operators.held] = -(np.arange(operators.held.size, dtype=np.int32) + _HELD_FIRST)
        self._slot = cp.asarray(slot)
        self._n = np.int32(n)
        if self._first_bad is None:   # the layout is fixed from here on (set_operators refuses another one)
            self._first_bad = cp.full(1, _NO_BAD_STEP, dtype=np.int32)
            self._energy = cp.zeros((), dtype=np.float64)
            self._dot = cp.empty((), dtype=np.float64)
            self._rhs = cp.empty(operators.free.size, dtype=np.float64)
            self._weighted = {name: cp.empty(n, dtype=np.float64) for name in ('mass', 'stiffness')}
        if operators.viscous is not None and 'viscous' not in self._weighted:
            self._weighted['viscous'] = cp.empty(n, dtype=np.float64)

    def start(self, t0, u0, v0, load) -> None:
        """LinearDynamics.start (host factor of M_FF), then the state uploaded."""
        super().start(t0, u0, v0, load)
        self._state = {name: cp.asarray(self._host[name], dtype=np.float64) for name in ('u', 'v', 'a', 'load')}
        self._load_base = self._state['load']
        self.n_load_uploads += 1
        self._send_held(self._host['u'][self.operators.held])

    @property
    def dissipated(self) -> float:
        """Dissipated energy [J] since the start (one host read)."""
        return self._dissipated_host if self._energy is None else float(self._energy.get())

    @dissipated.setter
    def dissipated(self, value) -> None:
        self._dissipated_host = float(value)
        if self._energy is not None:
            self._energy.fill(float(value))

    def _send_held(self, values) -> None:
        values = np.array(values, dtype=np.float64).reshape(-1)
        if values.size != self.operators.held.size:
            raise ValueError(f'{self.label()}: {values.size} held values for {self.operators.held.size} held dofs')
        if self._held_values is None or not np.array_equal(values, self._held_values):
            self._prescribed = cp.asarray(values if values.size else np.zeros(1))
            self._held_values = values

    # ---- loads ----
    def set_load_columns(self, columns) -> None:
        """Load vectors (k, n) of a unit value of each time-dependent load component (step's weights): uploaded."""
        columns = np.ascontiguousarray(columns, dtype=np.float64)
        if columns.ndim != 2 or columns.shape[1] != self.operators.n:
            raise ValueError(f'{self.label()}: load columns of shape {columns.shape}, expected (k, {self.operators.n})')
        self._load_columns = (cp.asarray(columns), None)
        self.n_load_uploads += len(columns)

    def _end_load(self, load, weights):
        """Device load at the end of the step (step's arguments); the present one when nothing changed."""
        present = self._state['load']
        if load is not None:
            load = np.asarray(load, dtype=np.float64)
            if load.shape != (self.operators.n,):
                raise ValueError(f'{self.label()}: load of shape {load.shape}, expected ({self.operators.n},)')
            self._load_base = cp.asarray(load)
            self.n_load_uploads += 1
            if self._load_columns is not None:
                self._load_columns = (self._load_columns[0], None)
            return self._load_base
        if weights is None:
            return present
        columns, last = self._load_columns
        weights = np.array(weights, dtype=np.float64)
        if weights.shape != (columns.shape[0],):
            raise ValueError(f'{self.label()}: {weights.size} load weights for {columns.shape[0]} load columns')
        if last is not None and np.array_equal(weights, last):
            return present
        self._load_columns = (columns, weights)
        index = 1 if present is self._load_buffers[0] else 0
        if self._load_buffers[index] is None:
            self._load_buffers[index] = cp.empty(self.operators.n, dtype=np.float64)
        target = self._load_buffers[index]
        _launch('load', self._n, (self._load_base, columns, cp.asarray(weights), target, np.int32(columns.shape[0]),
                                  self._n))
        return target

    # ---- steps ----
    def step(self, dt, load, held_values, weights=None) -> None:
        """One step of dt (LinearDynamics.step); class docstring for the arguments. step_seconds: the host time of the
        launches, without a device sync."""
        from ...solvers.cudss_factor import is_cudss_factor
        from ...solvers.pcg import device_vector_dot
        started = time.perf_counter()
        settings, products, weighted, state = self.settings, self._products, self._weighted, self._state
        beta = self.beta
        dt = float(dt)
        c0, c1, c2 = np.float64(1.0 / (beta * dt * dt)), np.float64(1.0 / (beta * dt)), np.float64(0.5 / beta - 1.0)
        step_size, gamma, alpha_f = np.float64(dt), np.float64(self.gamma), np.float64(self.alpha_f)
        n, slot = self._n, self._slot
        viscous = products['viscous']
        has_viscous = np.int32(viscous is not None)
        if held_values is not None:
            self._send_held(held_values)
        load0, load1 = state['load'], self._end_load(load, weights)
        x_mass, x_stiffness = weighted['mass'], weighted['stiffness']
        x_viscous = weighted.get('viscous', x_mass)   # not written without V
        _launch('predictor', n, (state['u'], state['v'], state['a'], self._prescribed, slot, x_mass, x_stiffness,
                                 x_viscous, step_size, c0, c1, c2, np.float64(self.alpha_m), alpha_f, gamma,
                                 np.float64(settings.rayleigh_alpha), np.float64(settings.rayleigh_beta), has_viscous,
                                 n))
        y_mass, y_stiffness = products['mass'](x_mass), products['stiffness'](x_stiffness)
        y_viscous = y_mass if viscous is None else viscous(x_viscous)   # not read without V
        _launch('right_hand_side', n, (load0, load1, y_mass, y_stiffness, y_viscous, slot, self._rhs, alpha_f,
                                       has_viscous, n))
        factor = self._jacobian_factor(dt)
        if is_cudss_factor(factor):
            correction = factor.solve(self._rhs)
        else:   # the runtime's host fallback (module header)
            correction = cp.asarray(np.ascontiguousarray(factor.solve_host(self._rhs.get()), dtype=np.float64))
        _launch('update', n, (state['u'], state['v'], state['a'], self._prescribed, correction, slot, x_mass,
                              self._first_bad, step_size, c0, c1, c2, gamma, np.int32(self.damped),
                              np.int32(len(self._unchecked)), n))
        if self.damped:   # trapezoidal dissipation of the step: dt middle^T C middle (middle in x_mass)
            middle, force = x_mass, x_stiffness
            if settings.rayleigh_alpha:
                products['mass'](middle)         # into y_mass, y_stiffness, y_viscous
            if settings.rayleigh_beta:
                products['stiffness'](middle)
            if viscous is not None:
                viscous(middle)
            _launch('damping', n, (y_mass, y_stiffness, y_viscous, force, np.float64(settings.rayleigh_alpha),
                                   np.float64(settings.rayleigh_beta), has_viscous, n))
            device_vector_dot(middle, force, self._dot)
            self._energy += dt * self._dot
        self.time += dt
        state['load'] = load1
        kept = self._host.get('load') if load1 is load0 else load
        self._host = {} if kept is None else {'load': kept}
        self.n_steps += 1
        self._unchecked.append(self.time)
        self.step_seconds += time.perf_counter() - started
        if len(self._unchecked) >= CHECK_STEPS:
            self.check_finite()

    def check_finite(self) -> None:
        """ValueError with the end time of the first step since the last check whose solution is not finite (one host
        read; nothing without a new step)."""
        if not self._unchecked:
            return
        times, self._unchecked = self._unchecked, []
        first = int(self._first_bad.get()[0])
        if first != _NO_BAD_STEP:
            self._first_bad.fill(_NO_BAD_STEP)
            raise ValueError(f'{self.label()}: the dynamic step to t = {times[first]:.6g} s is not finite')

    def forget_failure(self) -> None:
        """Drop the pending finite check (a fresh start follows)."""
        self._unchecked = []

    def energies(self, depth=1.0) -> dict:
        """LinearDynamics.energies by device products (one host read)."""
        from ...solvers.pcg import device_vector_dot
        self.check_finite()
        state, products = self._state, self._products
        kinetic = device_vector_dot(state['v'], products['mass'](state['v']))
        strain = device_vector_dot(state['u'], products['stiffness'](state['u']))
        kinetic, strain, dissipated = (float(value) * depth
                                       for value in cp.stack((0.5 * kinetic, 0.5 * strain, self._energy)).get())
        self.n_host_reads += 1
        return {'kinetic_energy': kinetic, 'strain_energy': strain, 'mechanical_energy': kinetic + strain,
                'dissipated_energy': dissipated}


class ProbeRowTable:
    """Device rows of the dof values a solid's point probes read, one launch per step (no host sync): the displacement
    components of the scalar dofs `shown` and the velocity and acceleration components of the dofs `rates` (int64,
    ascending), with their host times; take() downloads the rows and empties the table."""

    def __init__(self, shown, rates, components):
        self.shown, self.rates, self.components = shown, rates, int(components)
        flat = [(self.components * dofs[:, None] + np.arange(self.components)).reshape(-1)
                for dofs in (shown, rates, rates)]
        self._counts = (np.int32(flat[0].size), np.int32(flat[1].size))
        self.width = sum(part.size for part in flat)
        self._entries = cp.asarray(np.concatenate(flat).astype(np.int32))
        # booked (estimate): PROBE_TABLE_ROWS rows of float64
        self._rows = cp.empty((PROBE_TABLE_ROWS, self.width), dtype=np.float64)
        self.times = []

    @property
    def full(self) -> bool:
        return len(self.times) >= PROBE_TABLE_ROWS

    def append(self, integrator, t) -> None:
        """The present state of the integrator at time t [s] as the next row."""
        if self.full:
            raise RuntimeError('ProbeRowTable: append to a full table (take its rows first)')
        if self.width:
            state = integrator._state
            _launch('probe_row', self.width, (state['u'], state['v'], state['a'], self._entries, self._rows,
                                              np.int32(len(self.times)), *self._counts, np.int32(self.width)))
        self.times.append(float(t))

    def take(self) -> list:
        """[(t, displacement (len(shown), c), velocity, acceleration (len(rates), c))] of the rows, host float64 (one
        download); the table is empty after."""
        times, self.times = self.times, []
        values = cp.asnumpy(self._rows[:len(times)])
        ends = np.cumsum((self._counts[0], self._counts[1]))
        return [(t, *(part.reshape(-1, self.components) for part in np.split(row, ends)))
                for t, row in zip(times, values)]
