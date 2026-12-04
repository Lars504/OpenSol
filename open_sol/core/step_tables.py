"""StepTable: per-step values of an explicit stepper (source waveforms, DFT sample times) tabulated ahead in fixed
device rows read at a device step index, so every per-step launch keeps fixed arguments (CUDA step graphs)."""
import numpy as np

from .backend import cp
from .kernels import raw_twin

# Steps tabulated per refill: each row holds this many float32 / float64 values (16 / 32 kB); a refill evaluates every
# row's waveform on the host (vectorised) and uploads it in place on the current stream.
STEP_TABLE_STEPS = 4096
COUNT_STEP_LAUNCH = ((1,), (1,))


def _count_step_host(step_index):
    step_index[0] += 1


_count_step = raw_twin('core.step_table_count', cp.RawKernel(r'''
extern "C" __global__ void step_table_count(int* step_index)
{
    step_index[0] += 1;
}
''', 'step_table_count'), _count_step_host)


class StepTable:
    """Rows of STEP_TABLE_STEPS per-step values (one device array per row, fixed for the table's life) read by the
    step launches at the int32 device `step_index` (row[step_index[0]]); count_launch advances it on the device,
    advance_host mirrors it; prepare refills every row from the host clock when the window runs out, the clock moved
    (restore_solution) or n_step does not follow (rows of the same table stay in step)."""

    def __init__(self, xp, dt):
        self.xp = xp
        self.dt = float(dt)
        self.step_index = xp.zeros(1, dtype=np.int32)
        self._rows = {}            # key -> (device row, values(start_times, steps) -> host values)
        self._first_step = None    # n_step of entry 0 of the filled window (None: fill at the next prepare)
        self._start_times = None   # host float64 start time of each window step, then the end of the last one
        self._used = 0             # steps counted since the fill (host mirror of step_index)

    @property
    def empty(self) -> bool:
        return not self._rows

    def row(self, key, values, dtype):
        """Device row of `key` (created at the first call): values(start_times, steps) gives its STEP_TABLE_STEPS host
        values from the float64 start times of the window steps (one more entry: the end of the last step) and their
        int64 step numbers n_step; a new row refills the table at the next prepare."""
        found = self._rows.get(key)
        if found is not None:
            if found[0].dtype != np.dtype(dtype):
                raise ValueError(f'StepTable row {key!r} exists as {found[0].dtype}, asked for {np.dtype(dtype)}')
            return found[0]
        device_row = self.xp.zeros(STEP_TABLE_STEPS, dtype=dtype)
        self._rows[key] = (device_row, values)
        self._first_step = None
        return device_row

    def prepare(self, n_step, t_start, steps_ahead=1) -> None:
        """Before a step (block of `steps_ahead` steps) from (n_step, host clock t_start): refill unless the filled
        window holds them."""
        used = self._used
        if (self._first_step is not None and self._first_step + used == n_step
                and used + steps_ahead <= STEP_TABLE_STEPS and self._start_times[used] == t_start):
            return
        if steps_ahead > STEP_TABLE_STEPS:
            raise ValueError(f'StepTable holds {STEP_TABLE_STEPS} steps, a block of {steps_ahead} asked')
        self._fill(int(n_step), float(t_start))

    def _fill(self, n_step, t_start) -> None:
        """Window from n_step: start times by the engines' sequential float64 clock sum (t + dt per step, bit for bit),
        every row evaluated and uploaded in place, step_index reset to 0."""
        increments = np.full(STEP_TABLE_STEPS + 1, self.dt)
        increments[0] = t_start
        start_times = np.add.accumulate(increments)   # sequential: the same sums as the per-step host clock
        steps = n_step + np.arange(STEP_TABLE_STEPS, dtype=np.int64)
        for key, (device_row, values) in self._rows.items():
            host_values = np.asarray(values(start_times, steps))
            if host_values.shape != (STEP_TABLE_STEPS,):
                raise ValueError(f'StepTable row {key!r}: {host_values.shape} values, expected ({STEP_TABLE_STEPS},) '
                                 f'(a waveform that does not take arrays of times?)')
            host_values = np.ascontiguousarray(host_values, dtype=device_row.dtype)
            if self.xp is np:
                device_row[...] = host_values
            else:   # stream-ordered after the launches still reading the previous window
                device_row.set(host_values, stream=cp.cuda.get_current_stream())
        self.step_index.fill(0)
        self._first_step, self._start_times, self._used = n_step, start_times, 0

    def count_launch(self):
        """Zero-argument launch advancing step_index by one (fixed arguments: capturable)."""
        step_index = self.step_index
        grid, block = COUNT_STEP_LAUNCH

        def count():
            _count_step(grid, block, (step_index,))
        return count

    def advance_host(self) -> None:
        """Host mirror of one count launch (once per step, outside any captured block)."""
        self._used += 1


def half_step_times(start_times, dt):
    """float64 centre times t_start + dt / 2 of the window steps (the E-side source time, as the engines sum it)."""
    return start_times[:-1] + 0.5 * float(dt)


def sample_times(start_times, steps, sample_interval):
    """float64 end times t_start + dt of the window steps where (n_step + 1) % sample_interval == 0, NaN elsewhere
    (a DFT monitor's samples: NaN = no sample)."""
    times = start_times[1:].copy()
    times[(steps + 1) % int(sample_interval) != 0] = np.nan
    return times
