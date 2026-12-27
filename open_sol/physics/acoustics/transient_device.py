"""Device time stepping of pressure_acoustics_transient (gpu backend): the explicit central difference as one fused
launch per step replayed in step graphs, the Newmark step around a cuDSS solve, and the pressure probe table both fill;
the host route of solver_transient_fem is the reference they reproduce to round-off."""
# Equations, schemes and tallies: solver_transient_fem header. A stepper is built from a built physics for one step
# size, takes the host state by push and gives it back by pull; between them the device arrays are the state.
# Special dofs = the rows that need more than the bulk formula (held, loaded, damped; Newmark: also the free rows
# coupled to a driven held dof). special[dof] = compact index or -1; every per-boundary array and table is compact, so
# the bulk rows read one int32 more and nothing else. Signals: StepTable rows (float64) reached through a table of
# device pointers by a signal code; code FREE marks a free dof, ZERO a sound-soft one (held at 0).
# Energy tallies: per special dof in float64, added inside the step launches (no reduction, no sync per step), summed on
# the host when read. The tally rows are [work of the loads, work of the held reactions, damping loss].
# Explicit, per step: acoustic_explicit_step (stiffness product, load, held values, update, integral, tallies; p+
# overwrites p-, the two pressure arrays swap roles) and acoustic_record (probe row, both device counters).
# Newmark, per step: acoustic_newmark_rhs (M_f. q + C_f. r + f_f(t+) - A_fc p_c(t+); q = c0 p + c1 v + c2 a is left by
# the previous update, A_fc p_c is one signal entry per driven group and row), the cuDSS solve, acoustic_newmark_update
# (p, v, a, q, integral, load work), acoustic_newmark_boundary (reactions, damping loss) and acoustic_record. The
# solution array changes per solve and cuDSS cannot be captured, so Newmark steps run eagerly.
import numpy as np

from ...core.backend import to_host, write_host_into
from ...core.monitors import ProbeRows
from ...core.step_graphs import StepGraphCache
from ...core.step_tables import StepTable
from ...solvers.pcg import (CSR_LANE_CHOICES, CSR_ROW_SOURCE, CSR_THREADS, csr_grid, csr_lanes,
                            device_template_functions)
from .solver_transient_fem import NEWMARK_GAMMA, newmark_constants   # the solver imports this module on first use

STEP_GRAPHS = True         # False: every explicit launch eager (debugging)
STEP_BLOCK_STEPS = 32      # explicit steps replayed as one graph at most (a power of two)
_MAX_STEP_GRAPHS = 24      # 6 block lengths x 2 array roles, and the same again after a probe table grew
_CLOCK_RTOL = 1e-6         # of dt: the caller's t this close to the sequential clock is that clock (round-off of
#                            t0 + index x sub_dt), so sub-steps never refill the signal table
_RECORD_LAUNCH = ((1,), (128,))
FREE, ZERO = -1, -2        # signal codes besides the table rows (= the kernels' SIGNAL_FREE / SIGNAL_ZERO)

_SOURCE = CSR_ROW_SOURCE + r'''
#define SIGNAL_FREE -1
#define SIGNAL_ZERO -2

__device__ __forceinline__ double signal_value(const unsigned long long* signals, int code, int step) {
    return code < 0 ? 0.0 : ((const double*)signals[code])[step];
}

// sum over the entries of one compact row of value x signal[step]
__device__ __forceinline__ double signal_sum(const int* starts, const int* codes, const double* values,
                                             const unsigned long long* signals, int step, int s) {
    double sum = 0.0;
    for (int k = starts[s]; k < starts[s + 1]; ++k) sum += values[k] * signal_value(signals, codes[k], step);
    return sum;
}

// one leapfrog step: p_other holds p- and receives p+ (each row reads and writes only its own entry of it)
template<int LANES>
__global__ void acoustic_explicit_step(
        const int n_rows, const int n_special, const double half_dt, const int* indptr, const int* indices,
        const double* stiffness, const double* gain, const int* special, const double* p, double* p_other,
        double* integral, const double* mass_rate, const double* damping_rate, const int* held, const int* load_starts,
        const int* load_codes, const double* load_values, const unsigned long long* signals, const int* step_index,
        double* tallies) {
    CSR_ROW
    const double stiffness_p = csr_row_sum<LANES, double, double, double>(indptr, indices, stiffness, p,
                                                                          (const double*)0, row, active);
    if (!active || !first_lane) return;
    const double now = p[row], before = p_other[row];
    const int s = special[row];
    double next;
    if (s < 0) {
        next = 2.0 * now - before - gain[row] * stiffness_p;
    } else {
        const int step = step_index[0];
        const double load = signal_sum(load_starts, load_codes, load_values, signals, step, s);
        const double m = mass_rate[s], c = damping_rate[s];
        const bool is_free = held[s] == SIGNAL_FREE;
        next = is_free ? (load - stiffness_p + 2.0 * m * now - (m - c) * before) / (m + c)
                       : signal_value(signals, held[s], step);
        const double w = 0.5 * (next - before);
        tallies[s] += w * load;
        if (!is_free)
            tallies[(long long)n_special + s] += w * (m * (next - 2.0 * now + before) + c * (next - before)
                                                      + stiffness_p - load);
        tallies[2LL * n_special + s] += 2.0 * c * w * w;
    }
    p_other[row] = next;
    integral[row] += half_dt * (now + next);
}

// rhs over the free dofs
template<int LANES>
__global__ void acoustic_newmark_rhs(
        const int n_rows, const int* free_rows, const int* indptr, const int* indices, const double* mass,
        const double* predictor, const int* special, const int* load_starts, const int* load_codes,
        const double* load_values, const int* lift_starts, const int* lift_codes, const double* lift_values,
        const unsigned long long* signals, const int* step_index, const int* damping_starts, const int* damping_columns,
        const double* damping, const double c3, const double c4, const double c5, const double* p, const double* v,
        const double* a, double* rhs) {
    CSR_ROW
    const int dof = active ? free_rows[row] : 0;
    double sum = csr_row_sum<LANES, double, double, double>(indptr, indices, mass, predictor, (const double*)0, dof,
                                                            active);
    if (!active || !first_lane) return;
    const int s = special[dof];
    if (s >= 0) {
        const int step = step_index[0];
        sum += signal_sum(load_starts, load_codes, load_values, signals, step, s)
               + signal_sum(lift_starts, lift_codes, lift_values, signals, step, s);
        for (int k = damping_starts[s]; k < damping_starts[s + 1]; ++k) {
            const int j = damping_columns[k];
            sum += damping[k] * (c3 * p[j] + c4 * v[j] + c5 * a[j]);
        }
    }
    rhs[row] = sum;
}

// the Newmark kinematics of every active dof in place, the next predictor, and the work of the averaged loads
template<typename real>
__global__ void acoustic_newmark_update(
        const int n_rows, const real dt, const real c0, const real c1, const real c2, const real rate_old,
        const real rate_new, const int* free_slot, const int* special, const int* held, const int* load_starts,
        const int* load_codes, const real* load_values, const unsigned long long* signals, const int* step_index,
        const real* solution, real* p, real* v, real* a, real* predictor, real* integral, real* load_now, real* v_mean,
        real* tallies) {
    const long long thread = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (thread >= n_rows) return;
    const int row = (int)thread;
    const int s = special[row], slot = free_slot[row];
    const real p_old = p[row], v_old = v[row], a_old = a[row];
    const real p_new = slot >= 0 ? solution[slot] : signal_value(signals, held[s], step_index[0]);
    const real a_new = c0 * (p_new - p_old) - c1 * v_old - c2 * a_old;
    const real v_new = v_old + (rate_old * a_old + rate_new * a_new);
    p[row] = p_new;
    v[row] = v_new;
    a[row] = a_new;
    predictor[row] = c0 * p_new + c1 * v_new + c2 * a_new;
    integral[row] += 0.5 * dt * (p_old + p_new);
    if (s >= 0) {
        const real load = signal_sum(load_starts, load_codes, load_values, signals, step_index[0], s);
        const real mean = 0.5 * (v_old + v_new);
        tallies[s] += dt * mean * 0.5 * (load_now[s] + load);
        load_now[s] = load;
        v_mean[s] = mean;
    }
}

// held-dof reactions r = (M a + C v + K p - f)_c and their work, the damping loss v_mean . C v_mean
template<typename real>
__global__ void acoustic_newmark_boundary(
        const int n_special, const real dt, const int* held, const int* special, const int* held_starts,
        const int* held_columns, const real* held_mass, const real* held_stiffness, const int* damping_starts,
        const int* damping_columns, const real* damping, const real* p, const real* v, const real* a,
        const real* load_now, const real* v_mean, real* reaction, real* tallies) {
    const long long thread = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (thread >= n_special) return;
    const int s = (int)thread;
    real mean_sum = 0.0, rate_sum = 0.0;
    for (int k = damping_starts[s]; k < damping_starts[s + 1]; ++k) {
        const int j = damping_columns[k];
        mean_sum += damping[k] * v_mean[special[j]];
        rate_sum += damping[k] * v[j];
    }
    tallies[2LL * n_special + s] += dt * v_mean[s] * mean_sum;
    if (held[s] == SIGNAL_FREE) return;
    real force = rate_sum - load_now[s];
    for (int k = held_starts[s]; k < held_starts[s + 1]; ++k) {
        const int j = held_columns[k];
        force += held_mass[k] * a[j] + held_stiffness[k] * p[j];
    }
    tallies[(long long)n_special + s] += dt * v_mean[s] * 0.5 * (reaction[s] + force);
    reaction[s] = force;
}

// one probe row samples[row, k] = sum_i weights[k, i] p[positions[k, i]] and both device counters. One block: every
// thread reads the row before thread 0 advances it.
template<typename real>
__global__ void acoustic_record(const real* p, const int* positions, const real* weights, const int n_local,
                                const int n_probes, float* samples, int* row_counter, int* step_index) {
    const long long row = row_counter[0];
    for (int k = threadIdx.x; k < n_probes; k += blockDim.x) {
        real value = 0.0;
        for (int i = k * n_local; i < (k + 1) * n_local; ++i) value += weights[i] * p[positions[i]];
        samples[row * n_probes + k] = (float)value;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        row_counter[0] = (int)(row + 1);
        step_index[0] += 1;
    }
}
'''
_NAMES = (tuple(f'{name}<{lanes}>' for name in ('acoustic_explicit_step', 'acoustic_newmark_rhs')
                for lanes in CSR_LANE_CHOICES)
          + tuple(f'{name}<double>' for name in ('acoustic_newmark_update', 'acoustic_newmark_boundary',
                                                 'acoustic_record')))


def _function(name):
    return device_template_functions('acoustic_transient_steps', _SOURCE, _NAMES)[name]


def _device(xp, values, dtype):
    """C-contiguous device copy of flat host values, never empty (an empty cupy array is a null pointer)."""
    values = np.ascontiguousarray(values, dtype=dtype).reshape(-1)
    return xp.asarray(values if values.size else np.zeros(1, dtype=dtype))


def _index32(values, what) -> np.ndarray:
    """int32 copy of host indices / row starts (ValueError past the int32 range: the kernels index with int)."""
    values = np.asarray(values)
    if values.size and int(values.max()) > np.iinfo(np.int32).max:
        raise ValueError(f'pressure_acoustics_transient on the gpu backend: {what} past the int32 range '
                         f'({int(values.max()):,}): use the cpu backend')
    return values.astype(np.int32)


def _device_csr(xp, matrix) -> tuple:
    """(indptr, indices, data) of a host CSR on the device (int32 / float64)."""
    return (_device(xp, _index32(matrix.indptr, 'matrix entries'), np.int32),
            _device(xp, _index32(matrix.indices, 'unknowns'), np.int32), _device(xp, matrix.data, np.float64))


def _entry_table(xp, n_rows, entries) -> tuple:
    """Device (row starts, codes, values) of [(compact rows, signal code, values)] entries sorted by compact row."""
    rows = np.concatenate([np.zeros(0, dtype=np.int64)] + [np.asarray(item[0], dtype=np.int64) for item in entries])
    codes = np.concatenate([np.zeros(0, dtype=np.int32)] + [np.full(len(item[0]), item[1], dtype=np.int32)
                                                            for item in entries])
    values = np.concatenate([np.zeros(0)] + [np.asarray(item[2], dtype=np.float64) for item in entries])
    order = np.argsort(rows, kind='stable')
    starts = np.concatenate(([0], np.cumsum(np.bincount(rows, minlength=n_rows))))
    return (_device(xp, _index32(starts, 'load entries'), np.int32), _device(xp, codes[order], np.int32),
            _device(xp, values[order], np.float64))


def _union_rows(first, second) -> tuple:
    """(row starts, columns, values of first, values of second) of two host CSR blocks of one shape on the union of
    their patterns (columns ascending per row)."""
    n_rows, n_columns = first.shape

    def keys(matrix):
        rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(matrix.indptr))
        return rows * n_columns + matrix.indices
    key_sets = (keys(first), keys(second))
    pattern = np.unique(np.concatenate(key_sets))
    starts = np.concatenate(([0], np.cumsum(np.bincount(pattern // n_columns, minlength=n_rows))))
    values = [np.bincount(np.searchsorted(pattern, own), weights=matrix.data, minlength=pattern.size)
              for own, matrix in zip(key_sets, (first, second))]
    return starts, pattern % n_columns, *values


class PressureProbeRows(ProbeRows):
    """The pressure probes of one gpu physics: each sample row is filled by the acoustic_record launch of a device step
    (its first argument, the pressure array, comes from the stepper) or by append_host on the host route."""

    def __init__(self, xp):
        super().__init__(xp)
        self._maps = None         # device (positions, weights) of the probes' element dofs, int32 dofs per element
        self._step_index = None   # signal table counter of the current stepper, advanced by the same launch

    def bind(self, probes, positions, weights) -> None:
        """Take over the FieldProbes not sampled here yet (from the next row on) and set the active dofs (n_probes,
        n_local) and weights of all of them (the build, and every rebuild)."""
        for probe in probes:
            if not probe.recorded_by_rows:
                probe._attach(self, self._add_column(), self.n_rows)
        self._maps = (_device(self._xp, _index32(positions, 'unknowns'), np.int32),
                      _device(self._xp, weights, np.float64), np.int32(positions.shape[1]))
        self._launch = None

    def follow(self, step_index) -> None:
        """Advance this signal table counter with every recorded row."""
        self._step_index = step_index
        self._launch = None

    def restart(self) -> None:
        """Forget every row (all probes restart together: the caller clears them next)."""
        self.n_rows = self._parked_rows = 0
        self._row_counter.fill(0)

    def append_host(self, t, values) -> None:
        """Append one row of host float32 values at time t (the host route), after the device rows (parked first: a
        host sync, once per change of route)."""
        self.park(1)
        if self._parked is None or self._parked.shape[0] == self._parked_rows:
            grown = np.zeros((max(self._times.size, 2 * self._parked_rows), self.n_columns), dtype=np.float32)
            if self._parked is not None:
                grown[:self._parked_rows] = self._parked[:self._parked_rows]
            self._parked = grown
        while self.n_rows + 1 > self._times.size:
            self._grow_times()
        self._parked[self._parked_rows] = values
        self._parked_rows += 1
        self.stamp(t)

    def _build_launch(self):
        positions, weights, n_local = self._maps
        grid, block = _RECORD_LAUNCH
        return (_function('acoustic_record<double>'), grid, block,
                (positions, weights, n_local, self._n_columns_i32, self._samples, self._row_counter, self._step_index))


class _Signals:
    """The signal values of one step size: StepTable rows by code (index into the pointer table the kernels read)."""

    def __init__(self, xp, dt):
        self.table = StepTable(xp, dt)
        self._xp = xp
        self._codes = {}
        self._rows = []

    def code(self, signal, order, at_end) -> int:
        """Code of the order-th time derivative of a signal at the end (else the start) of a step; ZERO for None."""
        if signal is None:
            return ZERO
        key = (id(signal), int(order), bool(at_end))   # the physics keeps the signal
        if key not in self._codes:
            def values(start_times, steps):
                return signal.evaluate(start_times[1:] if at_end else start_times[:-1])[order]
            self._codes[key] = len(self._rows)
            self._rows.append(self.table.row(key, values, np.float64))
        return self._codes[key]

    def pointers(self):
        return _device(self._xp, np.array([row.data.ptr for row in self._rows], dtype=np.uint64), np.uint64)


class _DeviceStepper:
    """What both schemes share (module header): the special dofs with their held codes and load table, the signal clock,
    the probe rows and the energy tallies. `names`: the physics' host attributes that go stale with a device step."""

    vector_names = ()
    loads_at_end = False   # whether a step reads its loads at t + dt (Newmark) or t (explicit)

    def __init__(self, physics, dt, special_rows):
        xp = self.xp = physics.xp
        self.dt = float(dt)
        self.special_rows = special_rows
        self.n_special = int(special_rows.size)
        self._n_rows = np.int32(physics._n_active)
        self._n_special_i32 = np.int32(max(self.n_special, 1))   # the tally stride (never an empty array)
        special = self._special_host = np.full(physics._n_active, -1, dtype=np.int32)
        special[special_rows] = np.arange(self.n_special, dtype=np.int32)
        self._special = _device(xp, special, np.int32)
        self._signals = _Signals(xp, dt)
        held = np.full(self.n_special, FREE, dtype=np.int32)
        if physics._held.size:
            codes = np.array([self._signals.code(signal, 0, True) for signal in physics._held_signals], dtype=np.int32)
            held[special[physics._held]] = codes[physics._held_group]
        self._held = _device(xp, held, np.int32)
        self._loads = _entry_table(xp, self.n_special, [
            (special[load.ids], self._signals.code(load.signal, load.order, self.loads_at_end), load.values)
            for load in physics._loads])
        self._tallies = xp.zeros((3, int(self._n_special_i32)))
        self._tally_base = (0.0, 0.0, 0.0)
        self._n_step = 0       # steps since the build of this stepper (the signal table's step number)
        self._clock = None     # start time of the next step: the sequential sum t + dt
        self._probes = physics._probe_rows
        self._table = self._signals.table
        self._count_step = self._table.count_launch()
        if self._probes is not None:
            self._probes.follow(self._table.step_index)

    @property
    def names(self) -> tuple:
        return self.vector_names + ('tallies', 'sources')

    @property
    def n_step_graphs(self) -> int:
        return 0

    def _vector(self, name):
        """The device array of a physics state vector."""
        raise NotImplementedError

    def push(self, physics) -> None:
        """Take the host state over (in place: graphs keep their pointers)."""
        for name in self.vector_names:
            write_host_into(self._vector(name), getattr(physics, name))
        self._tally_base = (physics._work_loads, physics._work_reactions, physics._dissipated)
        self._tallies.fill(0)
        self._clock = None

    def pull(self, physics, names) -> None:
        """Write the named state (`names`) into the physics' host attributes: one transfer per vector, the tallies
        boundary-sized."""
        for name in names:
            if name == 'tallies':
                sums = to_host(self._tallies).sum(axis=1)
                physics._work_loads, physics._work_reactions, physics._dissipated = (
                    float(base + part) for base, part in zip(self._tally_base, sums))
            elif name == 'sources':
                self._pull_sources(physics)
            else:
                setattr(physics, name, np.array(to_host(self._vector(name)), dtype=np.float64))

    def _pull_sources(self, physics) -> None:
        raise NotImplementedError

    def _follow_clock(self, t) -> None:
        if self._clock is None or abs(t - self._clock) > _CLOCK_RTOL * self.dt:
            self._clock = float(t)

    def _begin(self, n_steps):
        """Before n_steps steps: room for their probe rows, their signal values; the record launch (None: no probe)."""
        record = None if self._probes is None else self._probes.next_launch(rows=n_steps)
        if not self._table.empty:
            self._table.prepare(self._n_step, self._clock, steps_ahead=n_steps)
        return record

    def _record(self, record, pressure) -> None:
        """The launch that ends a step: the probe row and the signal counter, or that counter alone."""
        if record is not None:
            function, grid, block, args = record
            function(grid, block, (pressure, *args))
        elif not self._table.empty:
            self._count_step()

    def _end(self, end_times) -> None:
        """Host mirrors of the steps just launched."""
        for t in end_times:
            self._n_step += 1
            self._clock += self.dt
            if not self._table.empty:
                self._table.advance_host()
            if self._probes is not None:
                self._probes.stamp(t)


class ExplicitDeviceStepper(_DeviceStepper):
    """The central difference on the lumped P1 mass (module header) of a built explicit physics at step dt [s]."""

    vector_names = ('_p', '_p_prev', '_integral')

    def __init__(self, physics, dt):
        damping = physics._lumped_damping
        super().__init__(physics, dt, np.unique(np.concatenate(
            [physics._held, np.flatnonzero(damping)] + [load.ids for load in physics._loads])).astype(np.int64))
        xp, dt = self.xp, self.dt
        stiffness = physics._stiffness
        rows = self.special_rows
        mass_rate, damping_rate = physics._lumped_mass / (dt * dt), damping / (2.0 * dt)
        # special rows never read the gain (a held row may have no lumped mass)
        gain = np.zeros(physics._n_active)
        plain = self._special_host < 0
        gain[plain] = 1.0 / mass_rate[plain]
        n = physics._n_active
        self._pressures = (xp.zeros(n), xp.zeros(n))
        self._integral = xp.zeros(n)
        self._current = 0      # which of _pressures holds p (the other p-)
        lanes = csr_lanes(n, int(stiffness.nnz))
        self._function = _function(f'acoustic_explicit_step<{lanes}>')
        self._grid = csr_grid(n, lanes)
        head = (self._n_rows, self._n_special_i32, np.float64(0.5 * dt), *_device_csr(xp, stiffness),
                _device(xp, gain, np.float64), self._special)
        tail = (self._integral, _device(xp, mass_rate[rows], np.float64), _device(xp, damping_rate[rows], np.float64),
                self._held, *self._loads, self._signals.pointers(), self._table.step_index, self._tallies)
        self._args = tuple((*head, self._pressures[now], self._pressures[1 - now], *tail) for now in (0, 1))
        self._graphs = StepGraphCache(xp, _MAX_STEP_GRAPHS, physics._label(), enabled=STEP_GRAPHS)

    @property
    def n_step_graphs(self) -> int:
        return self._graphs.n_captured

    def _vector(self, name):
        if name == '_integral':
            return self._integral
        return self._pressures[self._current if name == '_p' else 1 - self._current]

    def _pull_sources(self, physics) -> None:
        physics._load_now = physics._load(self._clock - self.dt)   # the load of the last step

    def advance(self, t, end_times) -> None:
        """Steps from t ending at the host times end_times (dt apart), runs of them replayed as one graph."""
        self._follow_clock(t)
        done = 0
        while done < len(end_times):
            remaining = len(end_times) - done
            n_block = 1 << (min(remaining, STEP_BLOCK_STEPS).bit_length() - 1) if self._graphs.enabled else 1
            self._advance_block(end_times[done:done + n_block])
            done += n_block

    def _advance_block(self, end_times) -> None:
        """One block through the step-graph cache; the key holds what is not fixed for this stepper's life: the length,
        the roles of the pressure arrays and the probe launch."""
        n_block, first = len(end_times), self._current
        record = self._begin(n_block)

        def block():
            for index in range(n_block):
                now = first ^ (index & 1)
                self._function(self._grid, (CSR_THREADS,), self._args[now])
                self._record(record, self._pressures[1 - now])
        self._graphs.run((n_block, first, id(record)), record, block)
        self._current = first ^ (n_block & 1)
        self._end(end_times)


class NewmarkDeviceStepper(_DeviceStepper):
    """The average-acceleration Newmark step (module header) of a built physics whose kept factor of step dt [s] is a
    cuDSS one."""

    vector_names = ('_p', '_v', '_a', '_integral')
    loads_at_end = True

    def __init__(self, physics, dt):
        damping, held, free = physics._damping, physics._held, physics._free
        lifts = self._driven_columns(physics)
        parts = [held] + [load.ids for load in physics._loads] + [free[rows] for _, rows, _ in lifts]
        if damping is not None:   # rows and columns: the damping loss reads v_mean at the columns
            parts += [np.flatnonzero(np.diff(damping.indptr)), damping.indices]
        super().__init__(physics, dt, np.unique(np.concatenate(parts)).astype(np.int64))
        xp, dt = self.xp, self.dt
        special, n_special, n = self._special_host, self.n_special, physics._n_active
        self._factor = physics._factor
        lift = _entry_table(xp, n_special, [(special[free[rows]], self._signals.code(signal, 0, True), -values)
                                            for signal, rows, values in lifts])
        if damping is None:
            damping_rows = (xp.zeros(n_special + 1, dtype=np.int32), _device(xp, (), np.int32),
                            _device(xp, (), np.float64))
        else:
            damping_rows = _device_csr(xp, damping[self.special_rows].tocsr())
        c0, c1, c2, c3, c4, c5 = newmark_constants(dt)
        self._constants = (c0, c1, c2)
        scalars = [np.float64(value) for value in (c0, c1, c2, dt * (1.0 - NEWMARK_GAMMA),
                                                   dt * NEWMARK_GAMMA)]
        self._p, self._v, self._a, self._predictor, self._integral = (xp.zeros(n) for _ in range(5))
        self._rhs = xp.zeros(free.size)
        self._load_now, self._v_mean, self._reaction = (xp.zeros(max(n_special, 1)) for _ in range(3))
        pointers, step_index = self._signals.pointers(), self._table.step_index
        lanes = csr_lanes(n, int(physics._mass.nnz))
        self._rhs_launch = (_function(f'acoustic_newmark_rhs<{lanes}>'), csr_grid(free.size, lanes), (CSR_THREADS,), (
            np.int32(free.size), _device(xp, free, np.int32), *_device_csr(xp, physics._mass), self._predictor,
            self._special, *self._loads, *lift, pointers, step_index, *damping_rows, np.float64(c3), np.float64(c4),
            np.float64(c5), self._p, self._v, self._a, self._rhs))
        free_slot = np.full(n, -1, dtype=np.int32)
        free_slot[free] = np.arange(free.size, dtype=np.int32)
        self._update_function = _function('acoustic_newmark_update<double>')
        self._update_grid = (max(1, -(-n // CSR_THREADS)),)
        self._update_head = (self._n_rows, np.float64(dt), *scalars, _device(xp, free_slot, np.int32), self._special,
                             self._held, *self._loads, pointers, step_index)
        self._update_tail = (self._p, self._v, self._a, self._predictor, self._integral, self._load_now, self._v_mean,
                             self._tallies)
        self._boundary_launch = None   # reactions and damping losses; nothing held or damped: both stay 0
        if n_special and (held.size or damping is not None):
            self._boundary_launch = (
                _function('acoustic_newmark_boundary<double>'), (max(1, -(-n_special // CSR_THREADS)),),
                (CSR_THREADS,), (self._n_special_i32, np.float64(dt), self._held, self._special,
                                 *self._held_rows(physics), *damping_rows, self._p, self._v, self._a, self._load_now,
                                 self._v_mean, self._reaction, self._tallies))

    @staticmethod
    def _driven_columns(physics) -> list:
        """[(signal, free rows, A_fc summed over the group's held dofs)] of the held groups with a signal (their dofs
        share one value; sound-soft groups lift nothing)."""
        columns = []
        for group, signal in enumerate(physics._held_signals):
            members = physics._held_group == group
            if signal is None or not members.any():
                continue
            column = physics._coupling @ members.astype(np.float64)
            rows = np.flatnonzero(column)
            columns.append((signal, rows, column[rows]))
        return columns

    def _held_rows(self, physics) -> tuple:
        """Device (row starts per special dof, columns, M values, K values) of the held rows."""
        xp, held = self.xp, physics._held
        if not held.size:
            return (xp.zeros(self.n_special + 1, dtype=np.int32), _device(xp, (), np.int32),
                    _device(xp, (), np.float64), _device(xp, (), np.float64))
        starts, columns, mass, stiffness = _union_rows(physics._mass_held, physics._stiffness_held)
        counts = np.zeros(self.n_special, dtype=np.int64)
        counts[self._special_host[held]] = np.diff(starts)   # held and special dofs both ascend: one entry order
        return (_device(xp, _index32(np.concatenate(([0], np.cumsum(counts))), 'held entries'), np.int32),
                _device(xp, columns, np.int32), _device(xp, mass, np.float64), _device(xp, stiffness, np.float64))

    def _vector(self, name):
        return getattr(self, name)

    def push(self, physics) -> None:
        super().push(physics)
        c0, c1, c2 = self._constants
        write_host_into(self._predictor, c0 * physics._p + c1 * physics._v + c2 * physics._a)
        if self.n_special:
            write_host_into(self._load_now, physics._load_now[self.special_rows])
            reaction = np.zeros(self.n_special)
            reaction[self._special_host[physics._held]] = physics._reaction
            write_host_into(self._reaction, reaction)

    def _pull_sources(self, physics) -> None:
        load = np.zeros(physics._n_active)
        load[self.special_rows] = to_host(self._load_now)[:self.n_special]
        physics._load_now = load
        physics._reaction = np.array(to_host(self._reaction)[self._special_host[physics._held]], dtype=np.float64)

    def advance(self, t, end_times) -> None:
        """Steps from t ending at the host times end_times (dt apart)."""
        self._follow_clock(t)
        for end_time in end_times:
            record = self._begin(1)
            function, grid, block, args = self._rhs_launch
            function(grid, block, args)
            solution = self._factor.solve(self._rhs)
            if solution.dtype != np.float64 or not solution.flags.c_contiguous:
                raise RuntimeError(f'Newmark device step: the factor returned a {solution.dtype} solution (contiguous '
                                   f'{solution.flags.c_contiguous}), the update kernel reads contiguous float64')
            self._update_function(self._update_grid, (CSR_THREADS,), (*self._update_head, solution, *self._update_tail))
            if self._boundary_launch is not None:
                function, grid, block, args = self._boundary_launch
                function(grid, block, args)
            self._record(record, self._p)
            self._end((end_time,))
