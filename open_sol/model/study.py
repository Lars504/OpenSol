"""Built-in study types and the study driver: build the spec (once per sweep value), run its StudyType and
report through plain CPU-only events (they cross to the GUI thread); sessions are closed explicitly."""
import math
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import numpy as np

from ..core import gpu_memory, run_log, run_times
from ..core.backend import array_module_of, cp, synchronize, to_host
from ..core.constants import C0, TENSOR_MESH
from ..core.damped_iteration import AndersonHistory
from ..core.iteration_log import IterationStream, record as iteration_record, recording as iteration_recording
from ..core.kernels import axis_first_reduce, twin
from ..core.machine import machine_record
from ..core.memory_estimate import EIGEN_SOLVE_PHASE
from ..core.memory_guard import guards_overridden
from ..core.memory_shortage import shortage_of, worst_shortage
from ..core.mirror import mirror_faces, parity_tag, sector_specs
from ..core.monitors import park_probe_rows
from ..core.renderer import primary_field_info
from ..core.solver_base import ResultNotSolved
from ..core.time_estimate import merge_time_checks, time_check, time_check_text
from ..core.wavelengths import resolved_wavelengths, wavelength_label
from ..coupling.coupling_term import CouplingTerm
from ..coupling.material_update import TimeDependentUpdate
from ..coupling.runner import JUST_AFTER, LoopTimes, coupling_span
from ..fem.domain3d import CutTooFine
from ..solvers import cudss_factor, rounding
from ..solvers.cudss_factor import cudss_orderings_kept
from ..solvers.host_direct import host_analyses_kept, library_notes, slow_mumps_blas
from ..solvers.roles import resolved_precision
from .across_sweep import across_sweep
from .analytic import (band_gap_texts, derived_references, field_on_elements, is_segment_3d, line_endpoints,
                       line_plane)
from .builder import build as build_model, external_memory_record, run_memory_record
from .meshing import element_meshes_kept
from .definition_helpers import SNAPSHOT_BYTE_LIMIT, SNAPSHOT_PIXELS, around_resonance, wavelength_range_issues
from .expressions import evaluate_parameters, evaluate_scalar
from .field_access import cut_plane
from .kept_fields import KeptFields, snapshot_bytes
from .reference_parameters import model_parameters
from .schema import (FREQUENCY_DOMAIN_STUDY, FREQUENCY_RESPONSE_STUDY, MODE_ANALYSIS_STUDY, RESULT_KINDS,
                     STATIONARY_STUDY, TIME_DEPENDENT_STUDY, Issue, Param, StudyType, get_registry, known_physics,
                     memory_check_level, node_label, resolve_values, solver_backend)
from ..core import host_memory
from .field_data import layer_axis
from .session import (LIVE_SOLUTION, ScalarNotReported, SelectedSolution, Snapshot, StoredSolution, blank_field,
                      earlier_derived_names, live_snapshot_index, snapshot_solution_names, solution_bytes)
from .repeated_warnings import RepeatedWarnings
from .result_views import count_text, rate_text
from .solver_hooks import (AbsorptionReporter, BiasedSolver, EigenProgressSolver, FinishedRunReporter,
                           HarmonicFrequencyPlanner, HarmonicSolver, JointModeSolver, ModeSolver, PrestressSolver,
                           PulsedHarmonicSolver, ReducedWavelengthSolver, SettlingSolver, SolutionStateSolver,
                           SourceReadingSolver, SteadyStateStopSolver, WarmStartSolver, hook_names)
from .switches import switches_of
from .run_extremes import LevelNotReached, RunExtremes, followed_values
from .time_corners import corner_issues
from .time_stages import STAGES_PARAM, Stage, plan_stages, stage_issues
from .varied_values import varied_values
from ..solvers.reduced_basis import SWEEP_METHODS as WAVELENGTH_SWEEP_METHODS

__all__ = [
    'Progress', 'LiveFrame', 'LiveResults', 'LogEvent', 'SweepStep', 'SweepValueDone', 'Built', 'BuildFailed',
    'StudyStarted', 'StudyFinished', 'StudyFailed', 'Cancelled', 'RunControl', 'run_study', 'build_session',
    'release_session', 'solve_stationary', 'register',
]

_LIVE_PIXELS = 250_000                 # default LiveFrame resolution
_SOLUTION_HOST_FRACTION = 0.25         # kept snapshot solutions (GUI runs): within this share of the free host RAM
_SOLUTION_FALLBACK_BYTES = 1 << 31     # ... or this when the free host memory cannot be queried
_LIVE_RESULT_POINTS = 4000             # samples per LiveResults timeseries
_LIVE_RESULT_PERIOD = 1.0              # s of wall time between LiveResults
_CHUNK_SECONDS = 0.1                   # target wall time of one runner.advance chunk
_PULSE_SOURCE_TESTS = 5                # _PulseClock: energy tests from half the source time to its end
# _PulseClock: (energy / shutoff level above which it holds, ticks to the next test / elapsed ticks)
_PULSE_TEST_SHARES = ((100.0, 1.0 / 8.0), (10.0, 1.0 / 16.0), (0.0, 1.0 / 32.0))
_PULSE_TICK_BLOCK = 32                 # _PulseClock: tests at whole blocks (as the step graphs), >= two apart
_PAUSE_POLL_SECONDS = 0.02
_CONVERGENCE_FLOOR = 1e-30
_GROWTH_STOP_ITERATIONS = 3            # successive growing relative changes (from iteration 4) that stop the loop
_BACKGROUND_STAGE = 'Background solve'  # Progress stage names (GUI / CLI progress text)
_PULSE_STAGE = 'FDTD pulse'
_WAVELENGTH_STAGE = 'Wavelength solves'
_MODE_STAGE = 'Mode solve'
# fixed-point monitor reductions; the NaN test keeps a NaN (a plain max would drop it and hide a diverged loop)
_NAN_KEEPING_MAX = '(a > b || a != a) ? a : b'
_max_abs_difference = cp.ReductionKernel(
    'T current, T previous', 'T change', 'current > previous ? current - previous : previous - current',
    _NAN_KEEPING_MAX, 'change = a', '0', 'open_sol_max_abs_difference')
_max_abs = cp.ReductionKernel('T values', 'T peak', 'values < 0 ? -values : values', _NAN_KEEPING_MAX, 'peak = a', '0',
                              'open_sol_max_abs')


def _peak(partials):
    """NaN-keeping max |.| of axis-first partial maxima (axis-first again while they are large: 3D fields)."""
    return axis_first_reduce(_max_abs, partials, combine=_peak)


# ---- events (plain dataclasses holding CPU data only; str() is the short line that run() prints) ----
def cells_text(nx, ny, nz, n_cells):
    """'nx x ny = n cells', 3D (nz > 1) 'nx x ny x nz = n cells' (also the CLI's)."""
    counts = f'{nx} x {ny}' if nz is None or nz <= 1 else f'{nx} x {ny} x {nz}'
    return f'{counts} = {n_cells:,} cells'


@dataclass
class Progress:
    """Study progress: fraction of the whole run, simulated t / t_end [s], ticks done and their wall-clock rate;
    tick_unit names a tick ('step', 'iteration', 'wavelength', 'mode solve', 'eigen solve', 'factorisation', 'channel
    solve'). stages: the run's stage names in order, stages[stage_index] the current one with its own fraction and
    wall time (None: fraction / wall_elapsed). Wall times and rates are run_clock seconds: a pause does not count.
    counted: (done, total, plural noun) of equal pieces of the whole run whose number is known beforehand (frequencies,
    runs, steps), () for any other progress: what a time left may be measured from (api.time_left).
    at_once: so many cases of the study run beside each other (model.parallel_cases): fraction, message and counted are
    those of the whole study, sweep or not; 0: one after another.
    building: a build's progress (build_session), kept when an outer study renames the stage (refinement levels,
    estimation evaluations: dataclasses.replace), so the run status still knows a build is running."""
    fraction: float
    t: float
    t_end: float
    tick: int
    wall_elapsed: float
    ticks_per_second: float
    message: str = ''
    tick_unit: str = 'step'
    stages: tuple = ()
    stage_index: int = 0
    stage_fraction: float | None = None
    stage_elapsed: float | None = None
    building: bool = False
    counted: tuple = ()
    at_once: int = 0

    def __str__(self):
        """'  42% t = ... / ... s, 1234 steps/s' (time-dependent; slow steps: '2.4 s per step') or '  42% <message>'
        (build, stationary); a run of several stages adds '[stage 2/3 <name> 45%]' after the run percentage."""
        percent = f'{100.0 * self.fraction:3.0f}%'
        if len(self.stages) > 1 and 0 <= self.stage_index < len(self.stages):
            stage_percent = 100.0 * (self.fraction if self.stage_fraction is None else self.stage_fraction)
            percent += (f' [stage {self.stage_index + 1}/{len(self.stages)} {self.stages[self.stage_index]} '
                        f'{stage_percent:.0f}%]')
        if self.t_end > 0.0:
            rate = rate_text(self.ticks_per_second, self.tick_unit)
            text = f'{percent} t = {self.t:.4g} / {self.t_end:.4g} s' + (f', {rate}' if rate else '')
            return f'  {text}' + (f'  {self.message}' if self.message else '')
        return f'  {percent} {self.message}'


def tick_count_text(summary) -> str:
    """'120 steps', '1 wavelength': a study summary's ticks counted in its tick_unit (GUI and run log share it)."""
    ticks = summary.get('ticks')
    return count_text('?' if ticks is None else ticks, summary.get('tick_unit') or 'step')


@dataclass
class LiveFrame:
    """Latest live field (session.FieldData, numpy values)."""
    field: object


@dataclass
class LiveResults:
    """(physics, feature) -> timeseries result dict, min / max decimated to <= 4000 samples ('decimation_stride')."""
    results: dict


@dataclass
class LogEvent:
    level: str      # 'info' | 'warning' | 'error'
    message: str
    of_build: bool = False   # said by a build: a later build of the same study does not repeat it (_WarningLog)
    replaces: tuple = ()     # warnings already in the log that this one says together, with the range of their numbers

    def __str__(self):
        return f'[{self.level}] {self.message}'


@dataclass
class SweepStep:
    """A sweep value is about to be built; index is 0-based. searching: a peak search adds values to the count."""
    index: int
    count: int
    parameter: str
    value: float
    searching: bool = False

    def __str__(self):
        """'sweep 1/3: P = 2' (the GUI's wording)."""
        return f'sweep {self.index + 1}/{self.count}: {self.parameter} = {self.value:g}'


@dataclass
class SweepValueDone:
    """A sweep value ended (computed or failed; index 0-based); sweep = a copy of the sweep table so far (the layout
    of StudyFinished.summary['sweep'], CPU data), so views fill in while the sweep runs."""
    index: int
    count: int
    parameter: str
    value: float
    sweep: dict

    def __str__(self):
        failed = any(entry['index'] == self.index for entry in self.sweep['failed'])
        return (f'sweep {self.index + 1}/{self.count}: {self.parameter} = {self.value:g} '
                + ('failed' if failed else 'done'))


@dataclass
class Built:
    """A build succeeded; summary is the session.BuildSummary; session_serial: BackendWorker's number of the new
    session (0 outside the worker), which app_state.worker_jobs passes with each call; elsewhere: the session was one of
    another process (model.parallel_cases) and is closed."""
    summary: object
    session_serial: int = 0
    elsewhere: bool = False

    def __str__(self):
        summary = self.summary
        return (f'built {cells_text(summary.nx, summary.ny, summary.nz, summary.n_cells)} in '
                f'{summary.build_seconds:.1f} s')


@dataclass
class BuildFailed:
    """A build failed; issues are model.schema.Issue (empty for non-model errors); out_of_memory: GPU OOM;
    build_memory: the builder's ledger so far + estimate (Session.build_memory layout), None before any GPU stage;
    memory_shortage: the core.memory_shortage.MemoryShortage when too little memory (host or GPU, refused beforehand
    or run out) is the only reason, else None."""
    message: str
    traceback: str
    issues: list
    out_of_memory: bool = False
    build_memory: dict | None = None
    memory_shortage: object = None

    def __str__(self):
        return f'[error] build failed: {self.message}'


@dataclass
class StudyStarted:
    def __str__(self):
        return 'study started'


@dataclass
class StudyFinished:
    """summary: status, wall_time, ticks + tick_unit, t_end, snapshot_times, snapshot_labels, live_snapshot (index of
    the snapshot holding the live state, None = the last), snapshot_solutions (per snapshot the physics whose fields
    the live session renders from a kept solution: Session.snapshot_field), stored_fields, stored_cuts, derived,
    derived_reference / derived_error (derived values with a reference), derived_series (the source-free derived
    values at every time_dependent / frequency_domain snapshot as an 'xy' dict of lists, None below 2 points),
    fixed_point (solve_stationary's record or None), study_seconds, results_seconds (the derived values and a sweep
    value's feature results after its study: output time; a subset of wall_time), solvers (_solver_records),
    solvers_at_study_start
    (the same at the study's start: counter-timed work done at build, or on a rerun of a kept build the earlier runs'
    work), rerun (a reused sweep build's later value: its counters are end - start), run_memory (builder.run_memory_record or None), external_memory
    (builder.external_memory_record: cuDSS outside the pool, or None), run_times (core.run_times: where the wall time
    went), parameters
    (of the session these values come from), sweep, sweep_index (the value they belong to; None without a sweep), session_live
    (False when no session is left to query: a sweep whose last value failed); frequency_domain adds wavelengths,
    mode_analysis n_modes (mode snapshots stored)."""
    summary: dict

    def __str__(self):
        summary = self.summary
        t_end_text = (f"t_end {float(summary.get('t_end', math.nan)):.6g} s, "
                      if summary.get('tick_unit', 'step') == 'step' else '')   # time-stepped studies only
        return (f"study finished ({summary.get('status')}): {tick_count_text(summary)}, "
                f"{t_end_text}wall {float(summary.get('wall_time', math.nan)):.2f} s")


@dataclass
class StudyFailed:
    """A study failed; out_of_memory: a GPU out-of-memory closed a session of this study; session_live: a session of
    this run is still open to query (False: the worker holds none); build_memory: on OOM the ledger + estimate of the
    build that ran out (or of the session whose run did), else None; run_times: where the time went until then
    (core.run_times), None when the run never started; memory_shortage: as BuildFailed (a sweep or parameter study:
    the largest one when every value failed for memory)."""
    message: str
    traceback: str
    out_of_memory: bool = False
    session_live: bool = False
    build_memory: dict | None = None
    run_times: dict | None = None
    memory_shortage: object = None

    def __str__(self):
        return f'[error] study failed: {self.message}'


_LOST_RUN = '; its results are NaN'   # end of lost_run_text
_LISTED_LOST_RUNS = 30                # sweep values / runs distinct_errors names per error


def lost_run_text(what, item, message) -> str:
    """Error line of one failed run of a study loop: 'sweep P = 2: <message>; its results are NaN' (what 'sweep P =',
    item '2'; neither holds ': ', the item no space: distinct_errors reads the line back)."""
    return f'{what} {item}: {message}{_LOST_RUN}'


def distinct_errors(messages) -> list:
    """The error texts of a run, each different error once: a failed build is told by BuildFailed, by the sweep value
    or run it cost (lost_run_text) and by StudyFailed, which quote it at their end. The values and runs that one error
    cost are listed behind it: '<error> (sweep P = 1, 2: the results are NaN)'."""
    entries = []   # [text, {what: [item, ...]}]
    for message in messages:
        text, what, item = str(message), None, None
        if text.endswith(_LOST_RUN):
            run, separator, cause = text.removesuffix(_LOST_RUN).partition(': ')
            if separator:
                text = cause
                what, _, item = run.rpartition(' ')
        entry = next((entry for entry in reversed(entries) if _same_error(text, what is not None, *entry)), None)
        if entry is None:
            entry = [text, {}]
            entries.append(entry)
        elif not entry[1] and len(text) > len(entry[0]):   # says more, as 'parity sector x: build failed: ...'
            entry[0] = text.removeprefix('study failed: ')
        if what is not None:
            entry[1].setdefault(what, []).append(item)
    return [text + ''.join(f' ({what} {_items_text(items)}: the results are NaN)' for what, items in lost.items())
            for text, lost in entries]


def _same_error(text, is_lost_run, entry_text, entry_lost) -> bool:
    """Whether text only quotes the entry of distinct_errors (or the entry it): a lost run joins the runs of another
    one only with the same words. Case aside: the log of a GUI has 'Build failed'."""
    text, entry_text = text.casefold(), entry_text.casefold()
    if not text or not entry_text or text == entry_text:
        return text == entry_text
    if is_lost_run:
        return not entry_lost and text.endswith(entry_text)
    return text.endswith(entry_text) or entry_text.endswith(text)


def _items_text(items) -> str:
    more = f' ... ({len(items)} in all)' if len(items) > _LISTED_LOST_RUNS else ''
    return ', '.join(items[:_LISTED_LOST_RUNS]) + more


class Cancelled(Exception):
    """Raised by RunControl.checkpoint once the study was cancelled."""


_PAUSED_TIME = threading.local()   # seconds this thread waited paused in RunControl.checkpoint


def paused_seconds() -> float:
    """Seconds the calling thread has waited paused in RunControl.checkpoint (since the thread started)."""
    return getattr(_PAUSED_TIME, 'seconds', 0.0)


def run_clock() -> float:
    """time.perf_counter() without the time this thread waited paused: the clock of Progress wall times, tick rates and
    the time-remaining estimates built on them (a Pause / Resume does not count as run time). The reported wall-clock
    totals (summary wall_time, study times) stay time.perf_counter()."""
    return time.perf_counter() - paused_seconds()


def checked_timing_runs(count) -> int:
    if isinstance(count, bool) or int(count) != count or count < 1:
        raise ValueError(f'timing_runs must be a whole number >= 1, got {count!r}')
    return int(count)


def checked_jobs(jobs):
    """RunControl.jobs: None, 'auto' or a whole number >= 1."""
    if jobs is None or jobs == 'auto':
        return jobs
    if isinstance(jobs, (bool, str)) or int(jobs) != jobs or jobs < 1:
        raise ValueError(f"jobs must be a whole number >= 1, 'auto' or None, got {jobs!r}")
    return int(jobs)


class RunControl:
    """Thread-safe pause / cancel flags and the live-field request shared by the GUI side and the running study;
    live_results=False (headless) skips building LiveResults; keep_solutions (GUI default; headless off): snapshots
    keep the solutions every field and cut renders from (Snapshot.solutions); timing: level of the run's times
    (core.run_times.LEVELS; the results are the same at each); timing_runs: how often run_study runs the model, one
    after the other, to compare their times (the results and events are those of the last); jobs: how many cases of a
    parameter study or sweep may run beside each other on the cpu (model.parallel_cases): a number, 'auto' (as many as
    cores and memory allow) or None (one after another, and a line in the log where more would save much time)."""

    def __init__(self, live_results=True, keep_solutions=True, timing='basic', timing_runs=1, jobs=None):
        self._lock = threading.Lock()
        self._paused = False
        self._cancelled = False
        self._live_field = None
        self.live_results = bool(live_results)
        self.keep_solutions = bool(keep_solutions)
        self.timing = run_times.checked_level(timing)
        self.timing_runs = checked_timing_runs(timing_runs)
        self.jobs = checked_jobs(jobs)

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    def pause(self):
        with self._lock:
            self._paused = True

    def resume(self):
        with self._lock:
            self._paused = False

    def cancel(self):
        with self._lock:
            self._cancelled = True

    def reset(self):
        """Clear pause and cancel; the live-field request is kept."""
        with self._lock:
            self._paused = False
            self._cancelled = False

    def set_live_field(self, physics, component, max_pixels=_LIVE_PIXELS):
        """Field streamed as LiveFrames (physics None = unique owner of the component)."""
        if int(max_pixels) < 1:
            raise ValueError(f'max_pixels must be >= 1, got {max_pixels}')
        with self._lock:
            self._live_field = (physics, component, int(max_pixels))

    def clear_live_field(self):
        """Back to the default live field (a new model: the old request names its physics)."""
        with self._lock:
            self._live_field = None

    @property
    def live_field(self):
        """(physics, component, max_pixels) requested for LiveFrames, or None (primary field of the first physics)."""
        with self._lock:
            return self._live_field

    def checkpoint(self, service=None):
        """service() on every call; raise Cancelled when cancelled; while paused keep calling service() every 20 ms
        (the time spent paused is taken off this thread's run_clock)."""
        paused_since = None
        try:
            while True:
                if service is not None:
                    service()
                with self._lock:
                    cancelled, paused = self._cancelled, self._paused
                if cancelled:
                    raise Cancelled('study cancelled')
                if not paused:
                    return
                if paused_since is None:
                    paused_since = time.perf_counter()
                time.sleep(_PAUSE_POLL_SECONDS)
        finally:
            if paused_since is not None:
                seconds = time.perf_counter() - paused_since
                _PAUSED_TIME.seconds = paused_seconds() + seconds
                run_times.book(run_times.OUTPUT_STEP, 'paused', seconds)

    def checkpoint_cancelled(self, service=None) -> bool:
        """checkpoint(service) as a flag: True when it raised Cancelled (the caller ends its loop)."""
        try:
            self.checkpoint(service)
        except Cancelled:
            return True
        return False


# ---- study driver ----
def run_study(spec, emit, control, build=None, service=None, on_session=None):
    """Build `spec` (once per sweep value), run its StudyType and emit events; errors become StudyFailed (a GPU OOM
    also closes the session). Returns the last built Session still alive or None; never closes one it did not build.
    The final event carries the run's times (core.run_times, at the level control.timing). control.timing_runs > 1:
    the earlier runs are closed before the next starts, tell nothing but a line each, and only their times stay."""
    earlier = []
    for index in range(1, control.timing_runs):
        finished = []
        session = _timed_run(spec, lambda event: isinstance(event, (StudyFinished, StudyFailed))
                             and finished.append(event), control, None, service, None, [])
        release_session(None, session)
        if not isinstance(finished[-1], StudyFinished) or finished[-1].summary['status'] != 'completed':
            earlier = []   # cancelled or failed: the last run says it
            break
        earlier.append(run_times.repeat_record(finished[-1].summary['run_times'], cold=index == 1))
        emit(LogEvent('info', f"timing run {index} of {control.timing_runs}: {earlier[-1]['wall_seconds']:.3g} s"))
    return _timed_run(spec, emit, control, build, service, on_session, earlier)


def _timed_run(spec, emit, control, build, service, on_session, earlier):
    """One run of run_study on a clock of its own; earlier: the entries of the runs before it."""
    backend = 'gpu' if solver_backend(spec) == 'gpu' else 'cpu'   # an unknown name: the build refuses it
    gpu = ({'synchronize': lambda: synchronize('gpu'), 'device_bytes': gpu_memory.pool_reserved_bytes}
           if backend == 'gpu' else {})
    peak_memory = host_memory.PeakMemory()

    def describe():
        times.memory = {'host': peak_memory.record(),
                        'steps': {key: {'device_peak_bytes': size} for key, size in times.device_peaks.items()}}
        times.machine = machine_record(backend)
        if 'mumps' in times.machine['versions'] and slow_mumps_blas():   # its times change with an OpenBLAS
            times.machine['versions']['mumps'] += ' on the reference BLAS'

    with run_times.recording(control.timing, **gpu) as times:
        times.backend, times.describe, times.repeats = backend, describe, earlier
        return _run_study(spec, emit, control, build, service, on_session, times)


def _run_study(spec, emit, control, build, service, on_session, times):
    """run_study on the clock `times`."""
    wall_start = time.perf_counter()
    if spec.study.sweep is None and (spec.across_values() or spec.across_curves()):   # validation warns of them
        spec = spec.copy()
        spec.drop_across_sweep()
    emit = warning_log = _WarningLog(emit, times)
    track_session = _SessionTrack(warning_log, on_session)
    failure = None   # _RunFailure (text): the exception itself is not kept
    try:
        with run_times.span(run_times.MODEL_STEP, run_times.LOADING_PHASE):   # the first run of a process imports
            registry = get_registry()
        if control.jobs not in (None, 1):
            from .parallel_cases import tell_serial   # it imports this module's helpers
            tell_serial(spec, registry, build, emit)
        # a cuDSS re-plan of a pattern planned in this study skips the reordering; a MUMPS / PARDISO factor of a
        # pattern analysed by an earlier session of the study refactors on that parked analysis; the solvers' iteration
        # values go to the active log (the GUI worker's) or one of this run (summary iteration_history)
        with (guards_overridden(memory_check_level(spec) == 'warning', lambda text: emit(LogEvent('warning', text))),
              cudss_orderings_kept(), host_analyses_kept(), iteration_recording() as iteration_log):
            if spec.study.estimation is not None:   # parameter estimation; validation refuses sweeps / adaptation
                from .study_estimation import run_estimation   # it imports this module's helpers
                summary = run_estimation(spec, registry, build, emit, control, service, track_session)
            elif spec.study.parameter_study is not None:   # runs over parameter sets; validation refuses the others
                from .study_sampling import run_parameter_study   # it imports this module's helpers
                with element_meshes_kept():   # sets with the same geometry reuse the element mesh
                    summary = run_parameter_study(spec, registry, build, emit, control, service, track_session)
            elif spec.study.adaptation is not None:   # mesh refinement levels (S7.7); validation refuses sweeps / sectors
                from .study_adaptation import run_adaptation   # it imports this module's helpers
                with element_meshes_kept():   # a level meshed for its memory judgement is built on that mesh
                    summary = run_adaptation(spec, registry, build, emit, control, service, track_session)
            elif _parity_sectors_requested(spec, registry):
                from .study_sectors import run_parity_sectors   # it imports this module's helpers
                with element_meshes_kept():   # sectors (and their sweep values) with the same mesh mesh once
                    summary = run_parity_sectors(spec, registry, build, emit, control, service, track_session)
            elif spec.study.sweep is None:
                summary = _run_single(spec, registry, build, emit, control, service, track_session)
            else:
                with element_meshes_kept():   # geometry-free sweep values reuse the element mesh
                    summary = _run_sweep(spec, registry, build, emit, control, service, track_session)
    except Exception as exc:
        failure = _record_failure(exc)
    if failure is not None:
        if failure.out_of_memory:   # OOM is a normal failure: close the session that ran out and return its memory
            build_memory = getattr(track_session.latest, 'build_memory', None)
            if build_memory is not None:
                emit(LogEvent('info', f'session that ran out: {gpu_memory.ledger_text(build_memory)}'))
            failure = failure._replace(build_memory=build_memory)
            try:
                release_session(track_session, track_session.latest, emit)   # resets latest to None
            except Exception as exc:   # logged, not raised: StudyFailed stays the run's final event
                emit(LogEvent('error', f'freeing GPU memory after the failed run: {_failure_message(exc)}'))
        warning_log.tell_repeated()
        _emit_study_failed(emit, failure, track_session.latest)
        return track_session.latest
    warning_log.tell_repeated()
    if summary is not None:
        summary['wall_time'] = time.perf_counter() - wall_start
        summary['build_seconds_total'] = track_session.build_seconds
        summary['build_stage_seconds_total'] = [[owner, seconds] for owner, seconds in track_session.stages.items()]
        summary['builds'] = track_session.builds
        summary['session_live'] = track_session.latest is not None   # False: a sweep's last value failed, nothing to query
        summary['iteration_history'] = iteration_log.saved()
        summary['run_times'] = times.record()
        if summary.get('time_check'):
            emit(LogEvent('info', time_check_text(summary['time_check'])))
        if control.live_results:   # the GUI: a headless run compares in its summary (api.run_pipeline)
            _tell_missed_tolerance(spec, track_session.latest, summary, emit)
        emit(StudyFinished(summary))
    return track_session.latest


class _SessionTrack:
    """on_session callback of one run_study: the latest session, and the sums over every build of the study (sweep
    values, refinement levels, parity sectors)."""

    def __init__(self, warning_log, on_session):
        self._log, self._on_session = warning_log, on_session
        self._followed_modes = {}   # physics -> the resonance a frequency window followed so far (resonance_window)
        self.latest = None
        self.build_seconds, self.builds, self.stages = 0.0, 0, {}   # stages: build ledger stage -> wall seconds

    def __call__(self, session):
        self.latest = session
        if session is not None:
            session.warning_log, session.followed_modes = self._log, self._followed_modes
            self._log.next_run()
            _share_followed_modes(session, self._followed_modes)
            self.add_build(*build_times(session))
        if self._on_session is not None:
            self._on_session(session)

    def add_build(self, build_seconds, stages):
        self.build_seconds += build_seconds
        self.builds += 1
        for owner, seconds in stages:
            self.stages[owner] = self.stages.get(owner, 0.0) + float(seconds)


def build_times(session) -> tuple:
    """(seconds of its build, [(ledger stage, seconds)]) of a session."""
    return session.build_seconds, list((session.build_memory or {}).get('seconds', ()))


def _tell_missed_tolerance(spec, session, summary, emit) -> None:
    """The warning of reference_check.session_warning into the log; a comparison that fails costs a line, never the
    run."""
    from .reference_check import session_warning   # it reads the session
    try:
        text = session_warning(spec, session, summary)
    except Exception as exc:   # text only
        text = f'results not compared with the references in the model: {_failure_message(exc)}'
    if text is not None:
        emit(LogEvent('warning', text))


def build_session(spec, emit, on_session=None, build=None, registry=None, live_parameters=()):
    """Emit Progress('Building'), build, on_session(session), emit Built; returns (session, None), or
    (None, BuildFailed) after releasing the partial build and then emitting BuildFailed. live_parameters: a reused
    sweep build's (builder.build keyword, passed only when set)."""
    with run_times.part('build'):
        return _build_session(spec, emit, on_session, build, registry, live_parameters)


def _build_session(spec, emit, on_session, build, registry, live_parameters):
    """build_session in the part 'build' of the run's times."""
    emit(Progress(0.0, 0.0, 0.0, 0, 0.0, 0.0, message='Building', stages=('Building',), building=True))
    # cached blocks of an earlier live session's run (api Results kept open) would count in the build peak and run memory
    gpu_memory.release_all(collect_garbage=False)
    baseline_bytes = gpu_memory.pool_used_bytes()
    # free chunk remainders release_all could not return (split around those Results' arrays): not this run's memory
    baseline_free_bytes = gpu_memory.pool_reserved_bytes() - baseline_bytes
    cudss_factor.reset_external_high_water()   # the outside-pool counters of the live cuDSS factors
    external_baseline_bytes = cudss_factor.external_live_bytes()   # factors of earlier open Results
    session = None
    failure = None
    try:
        if build is None:
            build = build_model
        if registry is None:
            registry = get_registry()
        options = {'live_parameters': frozenset(live_parameters)} if live_parameters else {}
        session = build(spec, registry=registry, log=_log_to(emit, of_build=True), **options)
        session.pool_baseline_bytes = baseline_bytes
        session.pool_baseline_free_bytes = baseline_free_bytes
        session.external_baseline_bytes = external_baseline_bytes
        summary = session.summary()
        gpu_memory.release_all(collect_garbage=False)   # cached blocks of the build temporaries back to the device
        if on_session is not None:
            on_session(session)
    except Exception as exc:   # record text only: the traceback keeps the failed build's frames (and arrays) alive
        out_of_memory = gpu_memory.is_out_of_memory(exc)
        issues = list(getattr(exc, 'issues', None) or ())
        if out_of_memory and not issues:
            message = gpu_memory.out_of_memory_message(exc)
            issues = [Issue('error', ('model',), message)]
        else:
            message = _failure_message(exc)
        build_memory = getattr(exc, 'build_memory', None) or getattr(session, 'build_memory', None)
        failure = BuildFailed(message, traceback.format_exc(), issues, out_of_memory=out_of_memory,
                              build_memory=build_memory, memory_shortage=shortage_of(exc))
    if failure is not None:
        if failure.build_memory is not None:   # where the failed build spent its time (and memory, after an OOM)
            if failure.out_of_memory:
                emit(LogEvent('info', gpu_memory.ledger_text(failure.build_memory)))
            emit(LogEvent('info', gpu_memory.ledger_time_text(failure.build_memory)))
        try:   # a session built before the tail failed is closed (and taken back from on_session) here
            release_session(on_session, session, emit=emit, baseline_bytes=baseline_bytes)
        except Exception as exc:   # logged, not raised: BuildFailed stays the build's only final event
            emit(LogEvent('error', f'freeing GPU memory after the failed build: {_failure_message(exc)}'))
        session = None
        emit(failure)   # after any leak warning
        return None, failure
    emit(Built(summary))
    return session, None


_COLLECTED_LIVE = {'bytes': None}   # (pool used, cuDSS external) bytes right after the last collecting release_session
COLLECT_WHEN_LIVE = 'when_live'     # release_session collect_garbage: only when the close left more than the last collect


@run_times.timed(run_times.MODEL_STEP, 'close the model, free its memory')
def release_session(on_session=None, session=None, emit=None, baseline_bytes=None, collect_garbage=True):
    """on_session(None), session.close(), then free cupy's pools (GPU thread; collect_garbage: gc.collect first;
    COLLECT_WHEN_LIVE: only when pool used or cuDSS external bytes after the close exceed what the last collect left,
    i.e. a reference cycle still holds device memory); with emit, pool use above the baseline (baseline_bytes, else
    session.pool_baseline_bytes) is logged as a leak. Returns the pool's used bytes after."""
    if baseline_bytes is None and session is not None:
        baseline_bytes = session.pool_baseline_bytes
    if on_session is not None:
        on_session(None)
    if session is not None:
        session.close()
    if collect_garbage == COLLECT_WHEN_LIVE:
        live, collected = (gpu_memory.pool_used_bytes(), cudss_factor.external_live_bytes()), _COLLECTED_LIVE['bytes']
        collect_garbage = live != (0, 0) and (collected is None or live[0] > collected[0] or live[1] > collected[1])
    gpu_memory.release_all(collect_garbage=collect_garbage)
    used_bytes = gpu_memory.pool_used_bytes()
    if collect_garbage:   # what stays live after a collect (_run_single skips the next one while it is unchanged)
        _COLLECTED_LIVE['bytes'] = (used_bytes, cudss_factor.external_live_bytes())
    if emit is not None and baseline_bytes is not None:
        residual_bytes = used_bytes - baseline_bytes
        if residual_bytes > gpu_memory.LEAK_TOLERANCE_BYTES:
            emit(LogEvent('warning', f'GPU memory leak: {gpu_memory.format_bytes(residual_bytes)} still allocated '
                                     f'after closing the previous session (pool used '
                                     f'{gpu_memory.format_bytes(used_bytes)}, baseline before its build '
                                     f'{gpu_memory.format_bytes(baseline_bytes)})'))
    return used_bytes


def _run_single(spec, registry, build, emit, control, service, on_session):
    """Build and run one spec; summary dict, or None after a build failure (StudyFailed emitted)."""
    # the last close collected already: gc.collect (25 ms) only while device arrays or cuDSS solvers are live beyond
    # what that collect left (pool used bytes were never 0 after a close: solidmech3d round 5)
    live = (gpu_memory.pool_used_bytes(), cudss_factor.external_live_bytes())
    release_session(on_session, collect_garbage=live != (0, 0) and live != _COLLECTED_LIVE['bytes'])
    session, failure = build_session(spec, emit, on_session, build=build, registry=registry)
    if failure is not None:
        emit(StudyFailed(f'build failed: {failure.message}', failure.traceback,
                         out_of_memory=failure.out_of_memory,
                         build_memory=failure.build_memory if failure.out_of_memory else None,
                         memory_shortage=failure.memory_shortage))
        return None
    emit(StudyStarted())
    summary = _run_built(session, spec, registry, emit, control, service)
    summary['sweep'], summary['sweep_index'] = None, None
    return summary


def _parity_sectors_requested(spec, registry):
    """True when the study setting parity_sectors is on (over the base parameters); False when it does not resolve
    (the build then reports the problem)."""
    try:
        study_type = registry.study_type(spec.study.type)
        values = resolve_values(study_type.params, spec.study.settings, model_parameters(spec))
    except Exception:   # reported by the build's validation
        return False
    return bool(values.get('parity_sectors'))


class _SweepPlan:
    """What the points of spec.study.sweep share, read before the first of them; ValueError / KeyError with the reason
    when the sweep cannot be set up."""

    def __init__(self, spec, registry, emit):
        sweep = spec.study.sweep
        self.parameter, self.values = sweep_values_of(spec)
        study_values = resolve_values(registry.study_type(spec.study.type).params, spec.study.settings,
                                      model_parameters(spec))
        self.warm_start = bool(study_values.get('warm_start'))   # absent (time_dependent) = cold
        self.goes_on = sweep.continue_previous is True   # hysteresis: from the previous value's state
        if self.goes_on:
            from .sweep_continue import refuse_misfits
            refuse_misfits(spec, registry)
        # build once, re-set the following loads per value
        self.live_parameters = _reusable_parameters(spec, registry, emit) if sweep.reuse_build is True else frozenset()


def _run_sweep(spec, registry, build, emit, control, service, on_session):
    """Run one spec copy per sweep value (_build_and_run), closing the previous value's session first -> last run's
    summary + 'sweep' table (_SweepTable: NaN / {} for failed values, listed in 'failed'; no live session if the last
    failed), or None (StudyFailed) if none ran. The releases after the first collect only the objects made since
    (_collect_baseline: ~25 ms -> ~1 ms each)."""
    try:
        plan = _SweepPlan(spec, registry, emit)
    except Exception as exc:   # text only; reported through the build path
        _fail_sweep_setup(spec, registry, build, emit, on_session, _record_failure(exc))
        return None
    from .parallel_cases import opened_cases   # it imports this module's helpers
    with (_collect_baseline(on_session),
          opened_cases(spec, registry, build, emit, control, service, on_session) as cases):
        sweep, status, session = _sweep_points(plan, spec, registry, emit, control, service, on_session, cases)
        return sweep.finish(status, session, on_session)


class _OwnCases:
    """The cases of a loop that computes each itself (parallel_cases.StudyCases without helpers)."""

    def __init__(self, build, emit):
        self.build, self.emit = build, emit

    def take(self, index, session) -> tuple:
        return None, session


def run_inner_sweep(spec, registry, build, emit, control, service, on_session, previous=None, started=False):
    """The sweep of spec as one run of a parameter study -> _RunOutcome: its summary is that of the last computed point
    with the sweep table and 'across_sweep', built the number of builds. Reused build, warm start, continued state and
    peak search act within this sweep alone. The caller holds the baseline of the collector and tells the run."""
    place = [0, 1, '']   # index, count, text of the point

    def point_emit(event):
        if isinstance(event, SweepStep):
            place[:] = event.index, event.count, f'{event.parameter} = {event.value:g}'
        elif isinstance(event, Progress):
            index, count, point = place
            emit(replace(event, fraction=min((index + _clamped_fraction(event)) / count, 1.0),
                         message=f'{point}: {event.message}' if event.message else point))
        elif not isinstance(event, SweepValueDone):
            emit(event)
    try:
        plan = _SweepPlan(spec, registry, point_emit)
    except Exception as exc:   # text only
        return _RunOutcome(previous, None, None, _record_failure(exc), started, 0, False)
    sweep, status, session = _sweep_points(plan, spec, registry, point_emit, control, service, on_session,
                                           _OwnCases(build, point_emit), session=previous, started=started)
    builds, failure = sweep.table['builds'], sweep.lost(status)
    if failure is not None:
        return _RunOutcome(session, None, None, failure, True, builds, sweep.first_run_failure is not None)
    summary = sweep.complete(status, session, on_session)
    return _RunOutcome(session if sweep.last_live else None, summary, None, None, True, builds, True)


def _sweep_points(plan, spec, registry, emit, control, service, on_session, cases, session=None, started=False):
    """The loop over the points of a sweep -> (_SweepTable, 'completed' | 'cancelled', the open session or None).
    session: the open one of an earlier run, closed before the first build."""
    parameter, sweep_values, goes_on = plan.parameter, plan.values, plan.goes_on
    live_parameters, reuse_build = plan.live_parameters, bool(plan.live_parameters)
    sweep = _SweepTable(spec, parameter, len(sweep_values), emit)
    if goes_on:
        sweep.table['continued'] = True
    search = _SweepPeak(spec.study.sweep, sweep_values, sweep) if spec.study.sweep.peak_value else None
    carried = None          # sweep_continue.carried_state of the last value (continue_previous only)
    warm_state = None       # host state of the last computed value (warm_start only), seeds the next build
    reused_session = None   # reuse_build: the kept session that takes the next value (None: build it)

    def check_reuse(built):   # a reuse_build sweep's new build: kept for every later value, or one build per value
        nonlocal reuse_build, live_parameters, reused_session
        if _build_takes_every_value(built, spec, registry, live_parameters, emit):
            reused_session = built
        else:
            reuse_build, live_parameters = False, frozenset()

    for index, value in enumerate(sweep_values if search is None else search.values()):
        taken, session = cases.take(index, session)   # computed in another process, or ahead of its turn
        if taken is None and index > 0 and control.checkpoint_cancelled(service):
            return sweep, 'cancelled', session
        emit(SweepStep(index, sweep.count, parameter, value, searching=search is not None))
        value_spec = sweep_value_spec(spec, parameter, value)
        if taken is not None:
            started = True
            taken.replay()
            sweep.table['builds'] += taken.builds
            if taken.failure is not None:
                sweep.fail(index, value, taken.failure, ran=taken.ran)
                sweep.append(index, value, value_spec)
            elif sweep.computed(index, value, taken.summary, live=taken.live):
                return sweep, 'cancelled', session
            else:
                sweep.append(index, value, value_spec, taken.summary, taken.results, taken.snapshots)
            continue
        kept = reused_session   # a run failure drops reused_session, so this is a computed value's session

        def prepare(run_session, index=index):   # called within this iteration (kept, value, warm_state of it)
            run_session.sweep_point = (index, value)
            if kept is not None:   # the kept build takes this value: loads re-set, run records dropped
                _take_values(run_session, {parameter: value}, registry, live_parameters, emit)
            if warm_state is not None:
                _seed_warm_start(run_session, warm_state, emit, value)
            if carried is not None:
                from .sweep_continue import continue_session
                continue_session(run_session, carried, parameter, value,
                                 _same_mesh_key(carried['mesh_key'], _mesh_key(run_session)))

        def finish(run_session, summary):   # -> (feature results, warm state for the next value)
            nonlocal carried
            if summary['status'] == 'cancelled':
                return {}, warm_state
            results = _feature_results(run_session, emit, summary)
            if goes_on:
                from .sweep_continue import carried_state
                carried = carried_state(run_session, value, _mesh_key(run_session))
            return results, _warm_start_state(run_session, value, warm_state) if plan.warm_start else warm_state

        with run_times.pass_(f'{parameter} = {value:g}', reused_build=kept is not None):
            outcome = _build_and_run(value_spec, registry, cases.build, cases.emit, control, service, on_session,
                                     previous=session, started=started, kept=kept, live_parameters=live_parameters,
                                     on_built=check_reuse if reuse_build else None, prepare=prepare, finish=finish)
        started, session = outcome.started, outcome.session
        sweep.table['builds'] += int(outcome.built)
        if outcome.failure is not None:   # NaN; the remaining values still run
            sweep.fail(index, value, outcome.failure, ran=outcome.ran)
            reused_session = None   # a failed run's state is not rerun: the next value builds anew
            sweep.append(index, value, value_spec)
            if goes_on:   # no later value has the state it should start from
                _break_branch(sweep, spec, parameter, sweep_values, index)
                break
            continue
        if sweep.computed(index, value, outcome.summary):   # cancelled: a partial run, not a sweep point
            return sweep, 'cancelled', session
        results, warm_state = outcome.extra
        sweep.append(index, value, value_spec, outcome.summary, results, session.snapshots)
    return sweep, 'completed', session


def _take_values(session, values, registry, live_parameters, emit):
    """A kept build takes the parameters {name: value}: following values re-set, run records dropped, and what the
    physics' checks say at them logged (the build was validated at its first values): the lines of the first values
    again with other numbers, for _WarningLog to fold, and lines new at a later value with that value."""
    if session.kept_checks is None:
        from .validate import KeptBuildChecks
        session.kept_checks = KeptBuildChecks(session.spec, registry, live_parameters)
    session.set_parameter_values(values)
    if session.warning_log is not None:
        session.warning_log.next_run()
    place = ', '.join(f'{name} = {value:g}' for name, value in values.items())
    for text, later in session.kept_checks.warnings(session.parameters):
        emit(LogEvent('warning', f'{place}: {text}' if later else text))
    session.reset_run_records()


class _SweepPeak:
    """The peak search of a sweep (SweepSpec.peak_value): values() gives the listed values, then those a PeakSearch asks
    for; the outcome is the table's 'peak': the record, or {'error': text} of a search that found none."""

    def __init__(self, sweep_spec, values, sweep):
        from .peak_search import PeakSearch   # peak searches only
        self._search = PeakSearch(values, sweep_spec.peak_kind, sweep_spec.peak_shape, sweep_spec.peak_tolerance,
                                  sweep_spec.peak_runs)
        self._name, self._start, self._sweep = sweep_spec.peak_value, values, sweep

    def values(self):
        """The sweep's values one by one; each must have its row in the table before the next is taken."""
        from .peak_search import PeakError, peak_text
        sweep, table = self._sweep, self._sweep.table
        for value in self._start:
            yield value
        for value, found in zip(table['values'], table['derived'][self._name]):
            self._search.tell(value, found)
        while True:
            try:
                value = self._search.ask()
            except PeakError as exc:
                table['peak'] = {'value_name': self._name, 'error': str(exc)}
                sweep.emit(LogEvent('error', f'peak search of {self._name} over {sweep.parameter}: {exc}'))
                return
            if value is None:
                table['peak'] = {'value_name': self._name, **self._search.record()}
                sweep.emit(LogEvent('info', peak_text(table['peak'], self._name, sweep.parameter)))
                return
            sweep.count += 1
            yield value
            self._search.tell(value, table['derived'][self._name][-1])


def _break_branch(sweep, spec, parameter, values, failed):
    """Rows of the values after the failed one of a continued sweep: lost, with the reason (too little memory too)."""
    from .sweep_continue import SWEEP_BROKEN
    text = SWEEP_BROKEN.format(parameter=parameter, value=values[failed])
    for index in range(failed + 1, len(values)):
        sweep.fail(index, values[index], _RunFailure(text, '', False, None, sweep.shortages[-1]))
        sweep.append(index, values[index], sweep_value_spec(spec, parameter, values[index]))


def _reusable_parameters(spec, registry, emit) -> frozenset:
    """The live parameters (sweep_reuse.live_parameter_names) of a reuse_build sweep or parameter study: a kept build
    re-sets what follows them. Empty (every run is built, with its log lines) after a refusal overridden by model_check;
    ValueError for one that is not."""
    from .sweep_reuse import live_parameter_names, reuse_issues, varied_study   # reused sweeps only
    issues = reuse_issues(spec, registry)
    refusals = [issue.message for issue in issues if issue.level == 'error']
    if refusals:   # validation of the full spec names every one at its node (_fail_sweep_setup)
        raise ValueError(f'reuse_build is refused: {refusals[0]}'
                         + (f' (and {len(refusals) - 1} more)' if len(refusals) > 1 else ''))
    for issue in issues:   # overridden refusals (model_check 'warning'): one build per value
        emit(LogEvent(issue.level, f'{node_label(issue.path)}: {issue.message}'))
    return frozenset() if issues else live_parameter_names(spec, *varied_study(spec)[0].varied_names())


def _build_takes_every_value(built, spec, registry, live_parameters, emit) -> bool:
    """Whether the first build of a reuse_build sweep or parameter study can take every later value; the reason goes to
    the log."""
    from .sweep_reuse import (design_repaints, non_rerun_physics, refused_reruns, unfollowed_values,
                              varied_study)   # reused sweeps only
    varied, word = varied_study(spec)
    cannot_rerun = non_rerun_physics(built)
    if cannot_rerun:   # their solvers cannot rerun a kept build: one build per value, as without reuse
        emit(LogEvent('info', f"{word} reuse_build: physics {', '.join(cannot_rerun)} cannot rerun a kept "
                              f'build (no reset_records); every {word} value is built'))
        return False
    refused = refused_reruns(built)
    if refused:
        emit(LogEvent('info', f"{word} reuse_build: {'; '.join(refused)}; every {word} value is built"))
        return False
    unfollowed = unfollowed_values(built, registry, live_parameters)
    if unfollowed:   # a flagged value whose apply set no follower would keep its build value
        emit(LogEvent('warning', f"{word} reuse_build: {'; '.join(unfollowed)} follows parameters but this "
                                 'build re-sets nothing for it (its apply calls no follow_parameters here: '
                                 f'a definition gap); every {word} value is built'))
        return False
    repainted = design_repaints(built)
    if repainted:
        emit(LogEvent('warning', f"{word} reuse_build: {'; '.join(repainted)} changes a material the design has scaled "
                                 f'by its density: every {word} value is built (the results are right, only the reuse '
                                 'is lost)'))
        return False
    written = [_coupling_targets(coupling) for coupling in built.runner.couplings]   # empty: every solver's materials
    for name, solver in built.runner.physics.items():
        if hasattr(solver, 'keep_start_materials') and any(not names or name in names for names in written):
            solver.keep_start_materials()
    labels = list(dict.fromkeys(follower.label for follower in built.context.parameter_followers))
    emit(LogEvent('info', f"{word} reuse_build: this build takes every value of {', '.join(varied.varied_names())}"
                          + (f" (re-set per value: {', '.join(labels)})" if labels else '')))
    return True


class _SweepTable:
    """Sweep table of one parameter sweep (`_run_sweep`, study_sectors `_run_sector_sweep`) and the loop's outcome:
    a row per computed or failed value (SweepValueDone after each), the computed summaries (summed_runs), the first
    failures, and finish() -> the final summary or StudyFailed. Extra per-value columns: `columns` (lists)."""

    def __init__(self, spec, parameter, count, emit, columns=()):
        self.spec, self.parameter, self.count, self.emit = spec, parameter, count, emit
        values = spec.run_values()   # those across the sweep: complete()
        self.derived_names = [derived.name for derived in values]
        self.reference_names = [derived.name for derived in values if derived.reference is not None]
        self.table = {'parameter': parameter, 'values': [], 'derived': {name: [] for name in self.derived_names},
                      'reference': {name: [] for name in self.reference_names},   # also failed values (parameters)
                      'error': {name: [] for name in self.reference_names},
                      'results': [], 'failed': [],   # failed: [{index, value, message, memory_shortage}], NaN / {}
                      'converged': [],   # per value: run_convergence, None (failed value or no iteration)
                      'derived_series': [],   # per value: the run's derived_series xy, or None
                      'derived_extremes': [],   # per value: the run's derived_extremes, or None
                      'builds': 0,   # model builds of the sweep (1 with reuse_build; sectors: every sector build)
                      **{name: [] for name in columns}}
        self.kept_fields = KeptFields(lambda text: emit(LogEvent('warning', text)), 'sweep value') if spec.study.sweep.keep_fields else None
        if self.kept_fields is not None:
            self.table['snapshots'] = []   # per value: its host Snapshots ([] for a failed value)
        if around_resonance(spec.study.settings or {}):
            self.table['resonance_window'] = []   # per value: its summary record, None for a failed value
        self.last_summary = None    # summary of the last computed value
        self.last_index = None      # its sweep value index
        self.last_live = False      # the last processed value was computed (its session is the live one)
        self.value_runs = []        # [(label, summary)] of every computed value (summed_runs)
        self.first_run_failure = None     # _RunFailure of the first value that reached its run
        self.first_build_failure = None   # ... of the first value whose build failed
        self.out_of_memory = False        # some value's session was closed after a GPU OOM
        self.shortages = []               # MemoryShortage or None of every failed value
        self.picks = {}                   # result key -> (sweep value, 'picked' text) of the last computed value

    def computed(self, index, value, summary, live=True) -> bool:
        """Record a computed value's run summary (a cancelled one too) -> True when it was cancelled (no row); live: its
        session is the open one."""
        self.last_summary, self.last_index, self.last_live = summary, index, live
        self.value_runs.append((f'{self.parameter} = {value:g}', summary))
        return summary['status'] == 'cancelled'

    def fail(self, index, value, failure, ran=True):
        """Record a failed value (_RunFailure; ran: it reached its run, else its build failed); its row follows."""
        self.emit(LogEvent('error', lost_run_text(f'sweep {self.parameter} =', f'{value:g}', failure.message)))
        self.table['failed'].append({'index': index, 'value': value, 'message': failure.message,
                                     'memory_shortage': _shortage_record(failure.memory_shortage)})
        self.shortages.append(failure.memory_shortage)
        self.last_live = False
        self.out_of_memory = self.out_of_memory or failure.out_of_memory
        if ran and self.first_run_failure is None:
            self.first_run_failure = failure
        elif not ran and self.first_build_failure is None:
            self.first_build_failure = failure

    def append(self, index, value, value_spec, summary=None, results=None, snapshots=(), **columns):
        """Append a value's row (summary None: a failed value, NaN / {} entries; snapshots: the computed value's, for
        keep_fields; columns: the extra columns' entries), then emit SweepValueDone."""
        table = self.table
        table['values'].append(value)
        table['converged'].append(None if summary is None else run_convergence(summary)[0])
        _append_derived_row(table, self.derived_names, self.reference_names, value_spec.derived_values, value_spec,
                            {} if summary is None else summary['derived'])
        self._tell_new_pick(value, results or {})
        table['results'].append({} if results is None else results)
        table['derived_series'].append(None if summary is None else summary.get('derived_series'))
        table['derived_extremes'].append(None if summary is None else summary.get('derived_extremes'))
        if 'resonance_window' in table:
            table['resonance_window'].append(None if summary is None else summary.get('resonance_window'))
        for name, entry in columns.items():
            table[name].append(entry)
        if self.kept_fields is not None:
            table['snapshots'].append([] if summary is None else self.kept_fields.take(snapshots))
        self.emit(SweepValueDone(index, self.count, self.parameter, value, sweep_table_copy(table)))

    def _tell_new_pick(self, value, results):
        """Warning where a feature that picks one of several solutions (result 'picked': a text that names it) picks
        another one than at the last computed value."""
        for key, result in results.items():
            picked = result.get('picked') if isinstance(result, dict) else None
            if not picked:
                continue
            before = self.picks.get(key)
            if before is not None and before[1] != picked:
                self.emit(LogEvent('warning', f'sweep {self.parameter} = {value:g}, {key}: {picked} is taken here, '
                                              f'{before[1]} at {before[0]:g}: the curve over the sweep joins two '
                                              'different solutions'))
            self.picks[key] = (value, picked)

    def finish(self, status, session, on_session):
        """-> the last computed value's summary + summed runs, status and 'sweep' / 'sweep_index'; when the last
        processed value failed its snapshot lists are cleared and `session` (that value's still open session, a non-OOM
        failed run's) is closed. None after StudyFailed when no value was computed."""
        failure = self.lost(status)
        if failure is not None:   # session: a non-OOM failed run's, still open (on_session holds it)
            _emit_study_failed(self.emit, failure, session)
            return None
        return self.complete(status, session, on_session)

    def lost(self, status):
        """_RunFailure of a sweep without one computed value, None otherwise."""
        if self.last_summary is not None:
            return None
        if status == 'cancelled':
            return _RunFailure('the sweep was cancelled before any value was computed', '', self.out_of_memory)
        failure = self.first_run_failure or self.first_build_failure
        verb = 'computed' if self.first_run_failure is not None else 'built'
        return _RunFailure(f"no value of the sweep over '{self.parameter}' could be {verb}; first error: "
                           f'{failure.message}', failure.traceback, self.out_of_memory, None,
                           worst_shortage(self.shortages))

    def complete(self, status, session, on_session):
        """finish of a sweep with a computed value."""
        summary, emit = self.last_summary, self.emit
        if not self.last_live:   # the last processed value failed: last_summary's snapshots went with its session
            _drop_live_results(summary, session, on_session, emit)
        summary.update(summed_runs(self.value_runs))
        summary['status'] = status
        summary['sweep'], summary['sweep_index'] = self.table, self.last_index
        across, texts = across_sweep(self.spec, self.table, self.count)
        if across is not None:
            summary['across_sweep'] = across
        for text in texts:
            emit(LogEvent('warning', text))
        for text in band_gap_texts(self.table):
            emit(LogEvent('info', text))
        return summary


def _drop_live_results(summary, session, on_session, emit):
    """The last run of a study loop failed: clear the snapshot lists of `summary` (the last computed run's, whose
    session is closed) and close `session` (the failed run's still open one, or None)."""
    summary.update(snapshot_times=[], snapshot_labels=[], live_snapshot=None, snapshot_solutions=[])
    if session is not None:   # its half-run session (non-OOM run failure) must not pose as the results
        release_session(on_session, session, emit)   # resets run_study's latest session


def _append_derived_row(table, derived_names, reference_names, derived_specs, value_spec, derived):
    """Append one sweep value's derived values (NaN when missing) and the references / errors of derived_specs (over
    value_spec's parameters) to the sweep table columns."""
    for name in derived_names:
        table['derived'][name].append(float(derived.get(name, math.nan)))
    references, errors, _ = derived_references(derived_specs,
                                               evaluate_parameters(value_spec.parameters, errors={}), derived)
    for name in reference_names:   # failing references were logged by the value's run
        table['reference'][name].append(float(references[name]))
        table['error'][name].append(float(errors[name]))


def summed_runs(labelled_summaries):
    """{ticks, study_seconds, results_seconds, time_check} summed over the run summaries [(label, summary)] of one
    study (sweep values, refinement levels, parity sectors); time_check merged with item labels '<label>: <item>'."""
    pairs = list(labelled_summaries)
    return {'ticks': sum(int(summary.get('ticks') or 0) for _, summary in pairs),
            'study_seconds': sum(float(summary.get('study_seconds') or 0.0) for _, summary in pairs),
            'results_seconds': sum(float(summary.get('results_seconds') or 0.0) for _, summary in pairs),
            'time_check': merge_time_checks((label, summary.get('time_check')) for label, summary in pairs)}


def sweep_value_spec(spec, parameter, value):
    """Copy of spec at one sweep value: the parameter set to it, no sweep, no analytic curves targeting 'sweep' (they
    belong to the whole sweep: api / GUI draw them from spec, else each value warns about them). A reuse_build or
    continue_previous sweep stays readable as study.reused_sweep (definition_helpers.reused_sweep,
    definition_solid_load_path.path_and_snap_memory: the estimates)."""
    return parameter_set_spec(spec, {parameter: value})


def parameter_set_spec(spec, values):
    """sweep_value_spec for several parameters {name: value}: a run of a parameter study. That study is cleared; a sweep
    within it stays, with what it gives across its points, and is the run."""
    value_spec = spec.copy()
    for name, value in values.items():
        value_spec.parameter(name).expression = repr(float(value))
    study = value_spec.study
    study.varied = varied_values(spec)
    if study.sweep is not None and study.parameter_study is not None:
        study.parameter_study = None
        study.sweep.keep_fields = False   # one run keeps what its last point leaves
        return value_spec
    varied = study.sweep if study.sweep is not None else study.parameter_study
    if varied is not None and (varied.reuse_build is True or getattr(varied, 'continue_previous', False) is True):
        study.reused_sweep = varied
    study.sweep = study.parameter_study = None
    value_spec.drop_across_sweep()
    return value_spec


def sweep_values_of(spec):
    """(parameter, [float sweep values]) of spec.study.sweep over the base parameters; KeyError / ValueError when the
    parameter is unknown or the list empty."""
    parameter = spec.study.sweep.parameter
    spec.parameter(parameter)   # KeyError naming the known parameters
    base_parameters = model_parameters(spec)
    values = [evaluate_scalar(value, base_parameters) for value in spec.study.sweep.point_values()]
    if not values:
        raise ValueError(f"the sweep over '{parameter}' has no values")
    return parameter, values


def sweep_table_copy(table):
    """Copy of a sweep table whose lists (and the lists of its dict columns) later values no longer extend; the result
    dicts, xy dicts and Snapshots inside are shared (never modified afterwards)."""
    return {key: (value if key == 'peak' else   # set once, at the end
                  {name: list(column) for name, column in value.items()} if isinstance(value, dict)
                  else list(value) if isinstance(value, list) else value)
            for key, value in table.items()}


def _fail_sweep_setup(spec, registry, build, emit, on_session, setup_failure, what='sweep'):
    """Report a sweep (or the `what` loop, e.g. 'parity sector') that cannot be set up through build_session(spec): its
    validation raises the ModelError with the node paths (BuildFailed; the build callback sees it) before any GPU
    work. Emits StudyFailed."""
    release_session(on_session)
    session, failure = build_session(spec, emit, on_session, build=build, registry=registry)
    if failure is not None:
        emit(StudyFailed(f'build failed: {failure.message}', failure.traceback, out_of_memory=failure.out_of_memory,
                         memory_shortage=failure.memory_shortage))
        return
    release_session(on_session, session, emit)   # a build callback that skips validation: drop the base build
    emit(StudyFailed(f'{what} set-up failed: {setup_failure.message}', setup_failure.traceback,
                     out_of_memory=setup_failure.out_of_memory, memory_shortage=setup_failure.memory_shortage))


class _RunFailure(NamedTuple):
    """A failed build or run as text (the exception is not kept: its traceback holds the run's GPU arrays): message,
    traceback text, out_of_memory (GPU OOM), after an OOM the ledger + estimate of the build that ran out (or of
    the session whose run did), else None, and the MemoryShortage when memory is the only reason (BuildFailed)."""
    message: str
    traceback: str
    out_of_memory: bool
    build_memory: dict | None = None
    memory_shortage: object = None


@dataclass
class _RunOutcome:
    """One _build_and_run: session (live: the computed one, or a non-OOM failed run's; None after a failed build or a
    GPU OOM), the run summary and what `finish` returned (None after a failure), the _RunFailure or None, whether
    StudyStarted has been emitted, whether this call built (else it reran a kept build) and whether the run was
    reached (False: the build failed)."""
    session: object
    summary: dict | None
    extra: object
    failure: _RunFailure | None
    started: bool
    built: bool
    ran: bool


@contextmanager
def _collect_baseline(on_session):
    """Around a study loop of several builds (sweep values, parity sectors, refinement levels, estimation points): one
    full release first, then gpu_memory.freeze_collect_baseline, so the loop's releases (_build_and_run:
    COLLECT_WHEN_LIVE) scan only the objects made since (~25 ms -> ~1 ms each); thawed on exit, before run_study's
    failure handler. Never nested (a thaw ends the outer freeze)."""
    release_session(on_session)
    gpu_memory.freeze_collect_baseline()
    try:
        yield
    finally:
        gpu_memory.thaw_collect_baseline()


def _build_and_run(spec, registry, build, emit, control, service, on_session, previous=None, started=False,
                   kept=None, live_parameters=(), on_built=None, prepare=None, finish=None, run_emit=None, label=''):
    """One item of a study loop -> _RunOutcome, in this order: release `previous` (the loop's earlier session or None;
    COLLECT_WHEN_LIVE) and build_session(spec) (both skipped with `kept`, a reused build that takes this run; previous
    is then ignored), on_built(session) after a new build (outside the try: its errors fail the study), StudyStarted
    unless `started`, then prepare(session), _run_built and finish(session, summary) (its value: the outcome's extra)
    in one try. A failure is kept as text only (_RunFailure, message prefixed by `label`; a build failure's is
    'build failed: ...'); a GPU OOM of the run logs the session's ledger and closes it at once (the next item starts
    from a freed GPU), a non-OOM failed run's session stays live (on_session holds it) for the caller to close or
    keep. emit takes the release, StudyStarted and the OOM close; run_emit (default emit) the build and the run."""
    run_emit = emit if run_emit is None else run_emit
    session, built = kept, kept is None
    if built:
        release_session(on_session, previous, emit if previous is not None else None,
                        collect_garbage=COLLECT_WHEN_LIVE)   # the close frees by refcount; gc only for a live cycle
        session, build_failure = build_session(spec, run_emit, on_session, build=build, registry=registry,
                                               live_parameters=live_parameters)
        if build_failure is not None:   # build_session released the partial build
            oom = build_failure.out_of_memory
            return _RunOutcome(None, None, None, _RunFailure(f'{label}build failed: {build_failure.message}',
                                                             build_failure.traceback, oom,
                                                             build_failure.build_memory if oom else None,
                                                             build_failure.memory_shortage),
                               started, True, False)
        if on_built is not None:
            on_built(session)
    if not started:
        emit(StudyStarted())
        started = True
    summary = extra = failure = None
    try:
        if prepare is not None:
            prepare(session)
        summary = _run_built(session, spec, registry, run_emit, control, service)
        if finish is not None:
            extra = finish(session, summary)
    except Exception as exc:   # text only: the traceback holds the run's arrays
        failure = _record_failure(exc)
    if failure is None:
        return _RunOutcome(session, summary, extra, None, started, built, True)
    failure = failure._replace(message=label + failure.message)
    if failure.out_of_memory:   # as run_study: close the session that ran out and return its memory
        build_memory = getattr(session, 'build_memory', None)
        if build_memory is not None:
            emit(LogEvent('info', f'session that ran out: {gpu_memory.ledger_text(build_memory)}'))
        failure = failure._replace(build_memory=build_memory)
        release_session(on_session, session, emit)
        session = None
    return _RunOutcome(session, None, None, failure, started, built, True)


def _emit_study_failed(emit, failure, session=None, prefix=''):
    """StudyFailed of a _RunFailure (message prefixed by `prefix`); session_live while `session` (a non-OOM failed
    run's) is still open."""
    emit(StudyFailed(prefix + failure.message, failure.traceback, out_of_memory=failure.out_of_memory,
                     session_live=session is not None, build_memory=failure.build_memory,
                     memory_shortage=failure.memory_shortage))


def _run_built(session, spec, registry, emit, control, service):
    """Run the spec's StudyType on a built session; per-run summary (status, ticks, t_end, snapshots, derived)."""
    study_type = registry.study_type(spec.study.type)
    if study_type.run is None:
        raise ValueError(f"study type '{study_type.name}' has no run function")
    values = resolve_values(study_type.params, spec.study.settings, session.parameters)
    session.keep_solutions = control.keep_solutions
    session.run_finished = False
    solvers_at_start = _solver_records(session)   # counter-timed work done at build (a factorisation in finalize)
    session.phase_memory = {}   # this run's measured_phase records
    study_start = time.perf_counter()
    with run_times.part('study'):
        try:
            with run_log.told_to(_log_to(emit)):
                additions = study_type.run(session, values, emit, control, service) or {}
        except Cancelled:   # a run that does not handle cancellation itself
            additions = {'status': 'cancelled'}
        except Exception:   # what the solvers found before the failure may be its cause
            _tell_solver_warnings(session)
            raise
        session.domain.backend.synchronize()   # kernels still queued belong to the study time (cpu: nothing)
    study_seconds = time.perf_counter() - study_start
    session.context.check_dynamic_ranges()   # range exits after the last periodic check raise too
    # the pool keeps its freed blocks during a run: reserved - baseline = kept + run high-water mark (VER-5); the cpu
    # backend has no pool and traces the build only (MemoryLedger), so it records no run memory; free blocks stranded
    # before the build are left out (a lower bound when the run reused them), at least the used-bytes growth
    unmeasured = session.pool_baseline_bytes is None or session.domain.backend.name == 'cpu'
    run_memory, run_memory_message = (None, '') if unmeasured else run_memory_record(
        session.build_memory,
        max(gpu_memory.pool_high_water_bytes() - session.pool_baseline_bytes - session.pool_baseline_free_bytes,
            gpu_memory.pool_used_bytes() - session.pool_baseline_bytes),
        unseen_bytes=session.pool_baseline_free_bytes)
    if run_memory_message:
        emit(LogEvent('warning', run_memory_message))
    external_memory, external_memory_message = None, ''
    if not unmeasured and session.external_baseline_bytes is not None:
        external_memory, external_memory_message = external_memory_record(
            session.build_memory,
            max(cudss_factor.external_high_water_bytes() - session.external_baseline_bytes, 0))
    if external_memory_message:
        emit(LogEvent('warning', external_memory_message))
    results_start = time.perf_counter()   # post-study result work (resonance fits, ...): 'results_seconds'
    with run_times.span(run_times.OUTPUT_STEP, 'derived values'):
        derived = session.derived_values()
        references, errors, messages = derived_references(spec.derived_values, session.parameters, derived)
    results_seconds = time.perf_counter() - results_start
    for message in messages:
        emit(LogEvent('warning', message))
    stored_keys = _stored_field_keys(session)
    summary = {'status': 'completed', 'ticks': 0, 'tick_unit': 'step', 't_end': float(session.time),
               'snapshot_times': [float(snapshot.time) for snapshot in session.snapshots],
               'snapshot_labels': [snapshot.label for snapshot in session.snapshots],
               'live_snapshot': live_snapshot_index(session.snapshots),
               'snapshot_solutions': snapshot_solution_names(session.snapshots),
               'stored_fields': stored_keys, 'stored_cuts': _stored_cut_records(session),
               'meshes': session.mesh_records(), 'field_meshes': field_meshes(session, stored_keys),
               'derived': derived, 'derived_reference': references, 'derived_error': errors, 'derived_series': None,
               'derived_extremes': {},
               'fixed_point': None,
               'study_seconds': study_seconds, 'results_seconds': results_seconds,
               'solvers': _solver_records(session),
               'solvers_at_study_start': solvers_at_start, 'rerun': session.reruns > 0, 'run_memory': run_memory,
               'external_memory': external_memory, 'phase_memory': session.phase_memory,
               'parameters': {name: float(value) for name, value in session.parameters.items()
                              if name not in switches_of(session.parameters)}}
    summary.update(additions)
    summary['time_check'] = _time_check(session, summary)
    session.run_finished = True
    tell_result_warnings(session, {})   # what the solvers added while the derived values were computed
    for name, solver in session.physics.items():
        if session.warning_log is not None and isinstance(solver, FinishedRunReporter):
            for text in solver.finished_run_warnings():
                session.warning_log.tell_solver(name, text)
    _tell_driven_rounding(session, [derived[value.name] for value in spec.derived_values
                                    if value.fit.rstrip('0123456789').rstrip('_') == 'q'], emit)
    return summary


def _time_check(session, summary):
    """summary time_check of the build's run-time estimate against this run (None without one); run_study logs it, once
    for all runs of the study."""
    estimate = getattr(session, 'time_estimate', None)
    if estimate is None or summary.get('status') != 'completed':
        return None
    return time_check(estimate, summary)


def field_meshes(session, keys):
    """{'physics.component': mesh name} of the keys whose physics the (open) session holds (S7.2)."""
    return {key: session.mesh_of(key.partition('.')[0]) for key in keys if key.partition('.')[0] in session.physics}


def _stored_cut_records(session):
    """[[axis, cell-centre position [m]]] of the stored cuts the snapshots hold (Snapshot.cuts order), [] without."""
    snapshot = next((snapshot for snapshot in reversed(session.snapshots) if snapshot.cuts), None)
    if snapshot is None:
        return []
    return [[str(plane[0]), float(plane[1])]
            for plane in (next(iter(fields.values())).plane for fields in snapshot.cuts if fields)]


def _solver_records(session):
    """{physics: {'roles': {role: {type, solver (node name, None = Automatic), backend, precision, settings (resolved
    values), counters}}, 'counters': the physics' own work_counters() (loops and solves outside a role)}}."""
    records = {}
    built = session.context.solver_records
    for name, physics in session.runner.physics.items():
        roles = {role: {'type': entry.resolved.solver_type.name, 'solver': entry.resolved.node,
                        'backend': entry.backend,
                        'precision': resolved_precision(entry.resolved.solver_type, entry.resolved.values),
                        'settings': dict(entry.resolved.values),
                        'counters': entry.runtime.work_counters() if hasattr(entry.runtime, 'work_counters') else {}}
                 for role, entry in built.get(name, {}).items()}
        counters = physics.work_counters() if hasattr(physics, 'work_counters') else {}
        if roles or counters:
            records[name] = {'roles': roles, 'counters': counters}
    return records


def _feature_results(session, emit, summary=None):
    """'physics.feature' -> result dict of every result feature (dft_fields: metadata only, no freq_index); a result
    that cannot be produced (an FDFD probe in an eigenfrequency sweep) is left out with a warning (once per key in the
    study), one that this study does not solve for (ResultNotSolved: the reactions of a support in an
    eigenfrequency study) with an info; a GPU OOM still raises. The wall seconds are added to the run summary's
    'results_seconds' (output time, not study time)."""
    results_start = time.perf_counter()
    try:
        with run_times.span(run_times.OUTPUT_STEP, 'feature results'):
            return _collected_feature_results(session, emit)
    finally:
        if summary is not None:
            summary['results_seconds'] = (float(summary.get('results_seconds') or 0.0)
                                          + time.perf_counter() - results_start)


def not_solved_text(key, exc) -> str:
    """Log text of a result left out by ResultNotSolved (sweep table, run summary: equal text is told once)."""
    return f'this study gives no result {key} ({exc})'


def _collected_feature_results(session, emit):
    """_feature_results without the timing."""
    results = {}
    tables = [(physics, name) for physics, name, kind in session.automatic_results() if kind == 'table']
    for physics, feature in _result_features(session, RESULT_KINDS) + tables:
        key = f'{physics}.{feature}'
        try:
            results[key] = session.feature_result(physics, feature)
            if 'export_bytes' in results[key]:     # the file of the last value alone is written
                results[key] = {name: item for name, item in results[key].items() if name != 'export_bytes'}
        except ResultNotSolved as exc:
            if session.warning_log.first(('not solved', key)):   # apart from the next: a later failure still warns
                emit(LogEvent('info', f'sweep: {not_solved_text(key, exc)}; it is left out of the sweep table'))
        except Exception as exc:   # text only: one result must not fail the sweep value
            if gpu_memory.is_out_of_memory(exc):
                raise
            if session.warning_log.first(('not available', key)):
                emit(LogEvent('warning', f'sweep: result {key} is not available ({_failure_message(exc)}); it is left '
                                         'out of the sweep table (further values not reported)'))
    tell_result_warnings(session, results)
    return results


def _warm_start_state(session, value, previous=None):
    """{'mesh_key', 'fields' {physics: host fields} of every solver with warm_start_fields (heat, potential, magnetic,
    solids), 'value' (this sweep value), 'earlier' ((value, fields) of the previous state on the same meshes, or None:
    the secant extrapolation)} to seed the next sweep value; host copies, so closing the session frees its GPU memory."""
    mesh_key = _mesh_key(session)
    fields = {name: solver.warm_start_fields() for name, solver in session.runner.physics.items()
              if isinstance(solver, WarmStartSolver)}
    earlier = None
    if previous is not None and _same_mesh_key(previous['mesh_key'], mesh_key):
        earlier = (previous['value'], previous['fields'])
    return {'mesh_key': mesh_key, 'fields': fields, 'value': float(value), 'earlier': earlier}


def _extrapolated_fields(latest, warm_state, name, value):
    """Fields of physics `name` linearly extrapolated in the sweep parameter to `value` from the last two states (every
    float array of equal shape in both; others as latest); the factor (value - last) / (last - earlier) is clamped to
    [-1, 1], never past one previous step. latest unchanged without an earlier state."""
    if warm_state['earlier'] is None:
        return latest
    earlier_value, earlier_fields = warm_state['earlier']
    before = earlier_fields.get(name) or {}
    step = warm_state['value'] - earlier_value
    if not before or step == 0.0 or not math.isfinite(step):
        return latest
    factor = min(1.0, max(-1.0, (float(value) - warm_state['value']) / step))
    result = {}
    for key, array in latest.items():
        previous = before.get(key)
        extrapolate = (isinstance(array, np.ndarray) and isinstance(previous, np.ndarray)
                       and array.shape == previous.shape and np.issubdtype(array.dtype, np.inexact))
        result[key] = array + factor * (array - previous) if extrapolate else array
    return result


def _mesh_key(session):
    """{mesh name: (cell widths per axis, window slices) or an element mesh's digest} of every built mesh."""
    return {name: (domain.mesh.digest if domain.grid_kind != TENSOR_MESH
                   else ([np.array(widths) for widths in domain.cell_widths()], domain.physical_window()))
            for name, domain in session.domains.items()}


def _same_mesh_key(previous, current):
    """True when two _mesh_key records describe the same meshes."""
    if previous.keys() != current.keys():
        return False
    for name, entry in current.items():
        before = previous[name]
        if isinstance(entry, str) or isinstance(before, str):
            if entry != before:
                return False
            continue
        (widths_before, window_before), (widths, window) = before, entry
        if not (len(widths_before) == len(widths) and window_before == window
                and all(np.array_equal(old, new) for old, new in zip(widths_before, widths))):
            return False
    return True


def _seed_warm_start(session, warm_state, emit, value):
    """Seed the solvers of a new build (sweep value `value`) from the previous value's _warm_start_state when the meshes
    are unchanged (a solver with warm_start_extrapolate True, the nonlinear solids: extrapolated over the last two
    values), then apply_now (runner order) every coupling reading only seeded slots, so the fixed point restarts from
    the last one."""
    if not _same_mesh_key(warm_state['mesh_key'], _mesh_key(session)):
        emit(LogEvent('info', 'warm start skipped: a mesh differs from the previous sweep value'))
        return
    physics = session.runner.physics
    seeded = set()
    for name, solver_fields in warm_state['fields'].items():
        solver = physics.get(name)
        if isinstance(solver, WarmStartSolver):
            if getattr(solver, 'warm_start_extrapolate', False):
                solver_fields = _extrapolated_fields(solver_fields, warm_state, name, value)
            seeded.update((name, slot) for slot in solver.seed_warm_start(solver_fields))
    for coupling in session.runner.couplings:
        if coupling.source_fields and coupling.source_fields <= seeded:
            with coupling_span(coupling):
                coupling.apply_now(physics)


# ---- built-in study types ----
def _steady_state_test(physics):
    """The test after every tick (MultiphysicsRunner.advance until): True when at least one physics has a steady-state
    stop rule (solver_hooks.SteadyStateStopSolver) and every physics with a rule reports it reached; None when no
    physics can have one."""
    solvers = [solver for solver in physics.values() if isinstance(solver, SteadyStateStopSolver)]

    def reached() -> bool:
        verdicts = [verdict for verdict in (solver.steady_state_stop() for solver in solvers) if verdict is not None]
        return bool(verdicts) and all(verdicts)
    return reached if solvers else None


_START_JUMP = 1e-3   # a value of t that differs by more, relative, just before and at the start of a run jumps there


def _solve_steady_start(session, values, emit, control, service, live) -> frozenset:
    """The steady states a time run starts from (PhysicsSolver.starts_steady): those physics, with every quasi-static
    one whose state reaches them and the couplings among them, as a stationary study solves them (solve_stationary at
    its default settings), at the values of the start time; other time-stepping physics they read keep their initial
    state. Returns the names of the solved physics, () without such a start."""
    runner = session.runner
    starters = runner.steady_starters()
    if not starters:
        return frozenset()
    names, inputs, couplings = runner.steady_start_system()
    emit(LogEvent('info', f"Initial state: the steady state of {', '.join(names)} with the values at t = {runner.t:g} s"
                          + (f", beside the initial state of {', '.join(inputs)}" if inputs else '')))
    for name in inputs:
        with run_times.work(name):
            getattr(runner.physics[name], 'solve_start', lambda t: None)(runner.t)
    settings = resolve_values(session.registry.study_type(STATIONARY_STUDY).params, {}, session.parameters)
    outcome = solve_stationary(session, names, {**settings, 'live_update_hz': values['live_update_hz']},
                               lambda event: None if isinstance(event, Progress) else emit(event), control, service,
                               live, label='Initial steady state', inputs=inputs, couplings=couplings)
    if outcome['status'] == 'cancelled':
        raise Cancelled
    _warn_start_jumps(runner, names, emit)
    return frozenset(names)


def _warn_start_jumps(runner, names, emit) -> None:
    """A warning for every value of time t that reaches the physics `names` (solved at the start) and jumps at the
    start: the start state holds the value after the jump. A field is compared cell by cell at the start state, and told
    at the place of its largest jump."""
    before, after = runner.t - JUST_AFTER * runner.dt_sync, runner.t + runner.dt_sync
    for update in runner.couplings:
        timed = isinstance(update, TimeDependentUpdate) or getattr(update, 'time_dependent', False)
        solved = [runner.physics[name] for name in runner.acts_on(update) if name in names]
        arrays = frozenset(getattr(update, 'grid_properties', ()))
        if not timed or not solved or arrays and all(arrays <= solver.storage_materials for solver in solved):
            continue
        try:
            later, earlier, now = (np.asarray(to_host(update.value_at(time, runner.physics)))
                                   for time in (after, before, runner.t))
        except (ValueError, ArithmeticError):   # not defined before the start: no value to compare with
            continue
        if not now.size:
            continue
        scale = max(float(np.max(np.abs(values))) for values in (earlier, now, later))
        change = np.abs(now - earlier)
        place = np.unravel_index(int(np.argmax(change)), change.shape)
        if not change[place] > _START_JUMP * scale:   # nan: not defined before the start
            continue
        first, second = (float(np.broadcast_to(values, change.shape)[place]) for values in (earlier, now))
        label = (update.name if isinstance(update, TimeDependentUpdate) else f"coupling '{update.name}'"
                 if isinstance(update, CouplingTerm) else f"material property '{update.name}'")
        emit(LogEvent('warning', f'{label} jumps at the start, from {first:g} to {second:g}: the steady start state '
                                 f'was solved with {second:g}. To start from the steady state of {first:g}, let the '
                                 'change come after the start: where(t > 0, after, before) instead of t >= 0'))


def _run_time_dependent(session, values, emit, control, service):
    """Advance the runner by `duration`, or through the `stages` one after the other (time_stages), in chunks of ~0.1 s
    wall time with live output and snapshots; flush the couplings at the end, also when cancelled."""
    runner = session.runner
    dt_sync = runner.dt_sync
    if not math.isfinite(dt_sync):
        raise ValueError('nothing steps in time (every physics is quasi-static); use a stationary study')
    duration = values['duration']
    output_interval = values['output_interval']
    if output_interval <= 0.0 and values['n_snapshots'] > 1:   # evenly spaced, the last one the final state
        output_interval = duration / (values['n_snapshots'] - 1)
    t_start = runner.t
    t_final = t_start + duration
    tick_start = runner.tick
    plan = plan_stages(values, dt_sync, runner.common_ticks, runner.step_change_refusal())
    staged = bool(plan)
    if not staged:
        plan = [Stage(duration, output_interval, dt_sync, None)]
    total_ticks = sum(stage.steps or round(stage.duration / stage.dt) for stage in plan)
    recorder = _SnapshotRecorder(session, emit, series_axis='time')
    live = _LiveFeed(session, control, emit, values['live_update_hz'])
    solver_warnings = _SolverWarnings(runner.physics, emit)
    device = session.domain.backend   # synchronize(): the device on the gpu, nothing on the cpu
    emit(LogEvent('info', f'Time-dependent study: {duration:.4g} s in {len(plan)} stages, {total_ticks} ticks' if staged
                  else f'Time-dependent study: {duration:.4g} s in steps of {dt_sync:.4g} s (~{total_ticks} ticks)'))
    first_output = staged or output_interval > 0.0   # the state at the start is stored
    chunk_ticks = 1
    steady_state = _steady_state_test(runner.physics)
    extremes = (RunExtremes(session, lambda text: emit(LogEvent('warning', text))) if followed_values(session.spec)
                else None)
    session.run_extremes = extremes

    def after_tick() -> bool:
        extremes.after_step()
        return steady_state is not None and steady_state()
    status = 'completed'
    progress_emit = _StageProgress(emit, ['Time stepping']).stage_emit('Time stepping')
    stepping_text = f"Stepping {', '.join(_physics_text(session, name) for name in runner.physics)}"

    def report(message):
        progress = _time_progress(runner, t_start, t_final, tick_start, wall_start, message,
                                  total_ticks if staged else None)
        if steady_state is None:   # else the run may end early
            progress.counted = (runner.tick - tick_start, total_ticks, 'steps')
        progress_emit(progress)

    def run_stage(stage, t_end):
        """The stage that starts now and ends at t_end; True when a steady state ends the whole run."""
        nonlocal chunk_ticks
        if stage.steps is not None:
            runner.change_step(stage.dt)
            emit(LogEvent('info', f'From t = {runner.t:.6g} s: {stage.duration:.6g} s in {stage.steps} steps of '
                                  f'{stage.dt:.6g} s'))
        stage_start, dt, half_tick = runner.t, runner.dt_sync, 0.5 * runner.dt_sync
        next_output = stage_start if first_output else math.inf
        while runner.t < t_end - half_tick:
            control.checkpoint(service)   # before the due snapshot: a cancel here leaves only the final one
            if runner.t >= next_output - half_tick:
                recorder.record()
                next_output = (math.inf if not stage.output_interval > 0.0
                               else _next_output_time(runner.t, stage_start, stage.output_interval, dt))
            chunk_start = time.perf_counter()
            ticks_done = runner.advance(chunk_ticks, min(t_end, next_output),
                                        until=steady_state if extremes is None else after_tick)
            device.synchronize()
            park_probe_rows()   # after the chunk's sync: long traces wait on the host, not on the device
            chunk_ticks = _next_chunk_ticks(chunk_ticks, ticks_done, time.perf_counter() - chunk_start)
            time.sleep(0)   # hand the GIL to the GUI thread (any positive sleep lasts >= ~1.4 ms on Windows)
            report(stepping_text)
            live.update()
            solver_warnings.check()
            if steady_state is not None and steady_state():
                emit(LogEvent('info', f'Periodic steady state reached: the run ends at t = {runner.t:.6g} s'))
                return True
        if stage.steps is not None:
            runner.t = t_end   # the summed steps are off by their rounding
        return False

    wall_start = run_clock()
    try:
        control.checkpoint(service)
        if runner.tick == 0 and runner.t < t_final - 0.5 * plan[0].dt:   # the state the first snapshot shows
            report('Solving the initial state')
            solved = _solve_steady_start(session, values, emit, control, service, live)
            for message in runner.start(show=first_output or extremes is not None, solved=solved):
                emit(LogEvent('info', f'Initial state: {message}'))
        if extremes is not None:
            extremes.after_step(at_start=True)
            extremes.attach()
        elapsed = 0.0
        for stage in plan:
            elapsed += stage.duration
            if run_stage(stage, t_start + elapsed):
                break
    except Cancelled:
        status = 'cancelled'
    finally:
        if extremes is not None:
            extremes.detach()
    runner.flush()
    if extremes is not None:
        extremes.after_step()   # what flush() solved last
        for text in extremes.texts():
            emit(LogEvent('info', text))
    runner.change_step()   # the steps of the build, for what runs on this session next
    _read_sources(runner.physics)
    solver_warnings.check()
    recorder.record(final=True)
    if extremes is not None:
        extremes.finished = True
    live.update(final=True)
    report(status.capitalize())
    ticks = runner.tick - tick_start
    if status == 'completed' and ticks == 0:
        emit(LogEvent('warning', f'duration {duration:.4g} s is shorter than half a time step ({dt_sync:.4g} s); '
                                 f'nothing was advanced'))
    return {'status': status, 'ticks': ticks, 't_end': runner.t, 'derived_series': recorder.derived_series(),
            'derived_extremes': {} if extremes is None else extremes.records()}


def solve_stationary(session, physics_names, values, emit, control, service, live=None,
                     label='Stationary study', inputs=(), log_solves=True, couplings=None):
    """Fixed point at t = 0 of the named physics and the couplings among them (runner prepared): Gauss-Seidel sweeps
    of the loop physics (loop-back transfers relaxed, or Anderson-mixed between sweeps with anderson_depth > 0) until
    their primary fields change by <= tolerance (and no relaxed / mixed material value is far from the one its state
    asks for: _worst_mismatch), max_iterations or a change that stops decreasing (a non-finite change
    raises, and a last solve that did not settle: solver_hooks.SettlingSolver), then one sweep of the sinks (fed by the
    loop) -> {status, iterations, relative_change, fixed_point};
    fixed_point = {converged, iterations, relative_change, tolerance}, None without a loop. inputs: physics held fixed
    (not stepped) whose couplings into the named physics apply before every sweep (feedback);
    log_solves False skips the solve_summary lines (repeated solves of a coupled wavelength scan); couplings: those to
    take instead of the runner's."""
    runner = session.runner
    subset = frozenset(physics_names)
    unknown = sorted(subset.difference(runner.physics))
    if unknown:
        raise KeyError(f"no physics {', '.join(unknown)}; built: {', '.join(runner.physics)}")
    physics = {name: solver for name, solver in runner.physics.items() if name in subset}
    inputs = frozenset(inputs)
    couplings = [coupling for coupling in (runner.couplings if couplings is None else couplings)
                 if _coupling_physics(coupling) <= subset | inputs and _coupling_physics(coupling) & subset
                 and not _coupling_targets(coupling) & inputs]
    loop, sinks = _stationary_roles(physics, couplings)
    loop_members = frozenset(loop)
    loop_schedule = _coupling_schedule(loop, [coupling for coupling in couplings
                                              if not _writes_only_sinks(coupling, loop_members)])
    sink_schedule = _coupling_schedule(sinks, [coupling for coupling in couplings
                                               if _writes_only_sinks(coupling, loop_members)])
    tolerance = values['tolerance']
    relaxation = values['relaxation']
    max_iterations = values['max_iterations'] if loop else 1
    # sweep 1 solves with loop-back slots from before this solve (a warm-start seed, the previous wavelength): its
    # change can be ~0 at a stale state (slug_flow_graetz sweep: every second value kept the previous T)
    loop_back = _has_loop_back(loop_schedule, loop)
    min_iterations = 2 if loop_back else 1
    mixer = _LoopBackMixer(values['anderson_depth'], relaxation) if loop_back and values['anderson_depth'] else None
    if mixer is not None:
        loop_schedule = _wrap_loop_back(loop_schedule, loop, lambda coupling: _MixedTransfer(coupling, mixer))
    elif relaxation != 1.0:
        loop_schedule = _wrap_loop_back(loop_schedule, loop, lambda coupling: _RelaxedTransfer(coupling, relaxation))
    # the change of sweep k >= 3 follows a step w f (compared / w); an Anderson step estimates the remaining error,
    # so only w < 1 (its first, relaxed step) still scales it
    change_scale = relaxation if mixer is None else min(relaxation, 1.0)
    if live is None:
        live = _LiveFeed(session, control, emit, values['live_update_hz'])
    solver_warnings = _SolverWarnings(physics, emit)
    convergence = _FixedPointMonitor(session, loop_members) if loop else None
    iteration_stream = _fixed_point_stream(loop, tolerance, mixer is not None, relaxation) if loop else None
    iteration = 0
    relative_change = math.inf
    first_change = math.nan   # relative change of iteration 1: start of the convergence scale
    loop_gain = math.nan   # ratio of the last two relative changes
    growing = 0            # successive iterations whose relative change did not decrease
    unsettled = None       # _Mismatch of a material value that keeps an iteration within tolerance from converging
    status = 'completed'
    # the loop fills [0, loop_share] of the fraction, the single sink pass the rest; the fraction never decreases
    loop_share = len(loop) / (len(loop) + len(sinks)) if loop else 0.0
    fraction = 0.0
    wall_start = run_clock()

    def report(message):
        emit(_count_progress(runner, fraction, iteration, wall_start, message, 'iteration'))

    def announce_loop_solve(name):   # before each solve: an FDFD factorisation can take minutes
        report(f'Iteration {iteration + 1} (at most {max_iterations}): solving {_physics_text(session, name)}')

    def announce_sink_solve(name):
        nonlocal fraction
        fraction = max(fraction, loop_share + (1.0 - loop_share) * sinks.index(name) / len(sinks))
        report(f'Solving {_physics_text(session, name)}')

    settling = [physics[name] for name in loop if loop_back and isinstance(physics[name], SettlingSolver)]
    for solver in settling:
        solver.solved_again = True
    try:
        while loop and iteration < max_iterations:
            control.checkpoint(service)
            if mixer is not None:
                mixer.mix(runner.physics)   # the mixed iterate this sweep starts from (re-injected from sweep 3)
            _gauss_seidel_sweep(runner, loop, loop_schedule, announce_loop_solve)
            iteration += 1
            if iteration == 1 and log_solves:
                _log_solve_summaries({name: physics[name] for name in loop}, emit, '')
            # sweeps 1 and 2 see unrelaxed slots (the first loop-back transfer has no previous value)
            previous_change = relative_change
            relative_change = convergence.relative_change() / (change_scale if iteration >= 3 else 1.0)
            loop_gain = relative_change / max(previous_change, _CONVERGENCE_FLOOR)
            # from iteration 4 on both changes carry the same 1/w scaling (and the cold first change is past)
            growing = (growing + 1 if iteration >= 4 and relative_change >= previous_change
                       and relative_change > tolerance else 0)
            if iteration == 1:
                first_change = relative_change
            iteration_record(iteration_stream, iteration, relative_change)
            fraction = max(fraction, loop_share * _fixed_point_fraction(iteration, max_iterations, first_change,
                                                                        relative_change, tolerance))
            report(f'Iteration {iteration}: relative change {relative_change:.2e} (tolerance {tolerance:.1e})')
            live.update()
            solver_warnings.check()
            if not math.isfinite(relative_change):
                raise RuntimeError(f'{label}: the coupling loop fields became non-finite (NaN / inf) in iteration '
                                   f'{iteration}; check the source power and the material data, or damp the loop '
                                   'with relaxation < 1')
            unsettled = None
            if relative_change <= tolerance and iteration >= min_iterations:
                unsettled = _worst_mismatch(loop_schedule, mixer, runner.physics, tolerance)
                if unsettled is None:
                    break
            if growing >= _GROWTH_STOP_ITERATIONS:
                break
        for solver in settling:
            solver.check_settled()
        if sinks:
            control.checkpoint(service)
            _gauss_seidel_sweep(runner, sinks, sink_schedule, announce_sink_solve)
            iteration = max(iteration, 1)   # without a loop the sink sweep is the single solve
            if log_solves:
                _log_solve_summaries({name: physics[name] for name in sinks}, emit, '')
            _read_sources(physics)
            fraction = 1.0
            report('Solved')
            live.update()
            solver_warnings.check()
        elif loop:   # a reader inside the loop (a space-charge beam) reports on its final state here
            _read_sources(physics)
            solver_warnings.check()
    except Cancelled:
        status = 'cancelled'
    finally:
        for solver in settling:
            solver.solved_again = False
    fixed_point = None
    # the loop's own stop rule: a loop-back sweep 1 sees stale slots, so its (small) change alone is no convergence
    converged = relative_change <= tolerance and iteration >= min_iterations and unsettled is None
    if convergence is not None:   # a cancelled loop counts as not converged unless it had already converged
        fixed_point = {'converged': converged, 'iterations': iteration,
                       'relative_change': relative_change, 'tolerance': tolerance}
    if convergence is not None and status == 'completed':
        if converged:
            emit(LogEvent('info', f'{label} converged after {iteration} iteration(s) '
                                  f'(relative change {relative_change:.2e})'))
        elif growing >= _GROWTH_STOP_ITERATIONS:
            emit(LogEvent('warning', f'{label} stopped after {iteration} iterations: the relative change did not '
                                     f'decrease for {_GROWTH_STOP_ITERATIONS} iterations in a row (now '
                                     f'{relative_change:.2e} > tolerance {tolerance:.2e}, |loop gain| ~ '
                                     f'{loop_gain:.2f} >= 1): lower the power, or set relaxation < 1 for an '
                                     'oscillating loop; a tolerance below the float32 noise floor stalls too'))
        elif unsettled is not None:
            emit(LogEvent('warning', f"{label} did not converge in {iteration} iterations: the fields change by only "
                                     f"{relative_change:.2e}, but the value of '{unsettled.name}' they were solved "
                                     f'with is up to {unsettled.applied:.3g} where the solved fields ask for up to '
                                     f'{unsettled.asked:.3g} (relative difference {unsettled.relative:.2g}). The '
                                     'result does not satisfy the model; this damped loop only works for a weak '
                                     'dependence. Raise max_iterations or relaxation; a sigma_dc or eps_dc written '
                                     'with E_abs on triangles or tetrahedra is solved without this loop'))
        elif relative_change <= tolerance:   # max_iterations below min_iterations
            emit(LogEvent('warning', f'{label} stopped after {iteration} iteration(s): a loop-back coupling needs at '
                                     f'least {min_iterations} before its relative change means convergence; raise '
                                     'max_iterations'))
        else:
            emit(LogEvent('warning', f'{label} did not converge in {max_iterations} iterations '
                                     f'(relative change {relative_change:.2e} > tolerance {tolerance:.2e})'))
    return {'status': status, 'iterations': iteration, 'relative_change': relative_change, 'fixed_point': fixed_point}


def _fixed_point_stream(loop, tolerance, anderson, relaxation):
    """core.iteration_log stream of solve_stationary's coupling loop over the loop physics."""
    method = 'Gauss-Seidel fixed-point iteration' + (', Anderson mixing' if anderson else '') + (
        f', relaxation {relaxation:g}' if relaxation != 1.0 else '')
    return IterationStream('study/fixed_point', ', '.join(loop),
                           "making the coupled physics consistent: each is solved again with the others' newest fields",
                           method, 'largest relative change of the primary fields between iterations',
                           tolerance=tolerance, solve_label='fixed-point run')


def _run_stationary(session, values, emit, control, service):
    """Steady solve of every physics at t = 0 (solve_stationary over all of them; with a BiasedSolver the bias group
    first: _solve_biased_stationary), then the final snapshot."""
    runner = session.runner
    runner.prepare()
    recorder = _SnapshotRecorder(session, emit)
    live = _LiveFeed(session, control, emit, values['live_update_hz'])
    biased = {name: solver.bias_physics for name, solver in runner.physics.items()
              if isinstance(solver, BiasedSolver) and solver.bias_physics}
    if biased:
        outcome = _solve_biased_stationary(session, biased, values, emit, control, service, live)
    else:
        stage_emit = _StageProgress(emit, ['Stationary solve']).stage_emit('Stationary solve')
        outcome = solve_stationary(session, list(runner.physics), values, stage_emit, control, service, live=live)
    recorder.record(final=True)
    live.update(final=True)
    return {'status': outcome['status'], 'ticks': outcome['iterations'], 'tick_unit': 'iteration',
            't_end': runner.t, 'fixed_point': outcome['fixed_point']}


_STATIC_BIAS_STAGE = 'Static bias solve'
_SMALL_SIGNAL_STAGE = 'Small-signal solve'


def _solve_biased_stationary(session, biased, values, emit, control, service, live):
    """Stationary solve with BiasedSolvers ({name: bias physics name}): the bias physics and every physics feeding them
    through couplings (closure of _feeds_members) to their fixed point, then bind_bias of each biased solver (its log
    lines emitted), then the remaining physics with the bias group as inputs. ValueError when a biased physics feeds
    its own bias (no static state to linearise about) or names an unknown physics. The solve_stationary outcome of the
    second group, with the iterations of both."""
    runner = session.runner
    names = list(runner.physics)
    unknown = sorted({bias for bias in biased.values() if bias not in runner.physics})
    if unknown:
        raise ValueError(f"bias_physics {', '.join(repr(name) for name in unknown)} is not a built physics; built: "
                         f"{', '.join(names)}")
    first = set(biased.values())
    while True:
        feeding = [name for name in names if name not in first
                   and _feeds_members(name, runner.couplings, frozenset(first))]
        if not feeding:
            break
        first.update(feeding)
    looped = sorted(first.intersection(biased))
    if looped:
        raise ValueError(f"physics '{looped[0]}' linearises about bias_physics '{biased[looped[0]]}' but feeds it "
                         'through couplings: the static bias must not depend on the small-signal solve (solve them in '
                         'separate studies, or drop the coupling)')
    first_names = [name for name in names if name in first]
    rest = [name for name in names if name not in first]
    stages = _StageProgress(emit, [_STATIC_BIAS_STAGE, _SMALL_SIGNAL_STAGE])
    bias_outcome = solve_stationary(session, first_names, values, stages.stage_emit(_STATIC_BIAS_STAGE), control,
                                    service, live=live, label=_STATIC_BIAS_STAGE)
    if bias_outcome['status'] != 'completed':
        return bias_outcome
    for name in biased:
        for level, text in runner.physics[name].bind_bias(runner.physics):
            emit(LogEvent(level, f"physics '{name}': {text}"))
    outcome = solve_stationary(session, rest, values, stages.stage_emit(_SMALL_SIGNAL_STAGE), control, service,
                               live=live, inputs=first_names)
    return {**outcome, 'iterations': bias_outcome['iterations'] + outcome['iterations'],
            'fixed_point': outcome['fixed_point'] or bias_outcome['fixed_point']}


def _run_frequency_domain(session, values, emit, control, service):
    """Background physics to a stationary fixed point, background -> harmonic couplings once, the pulse of the
    time-stepped harmonic physics (FDTD, _run_harmonic_pulse), then per wavelength solve_harmonic of every harmonic
    physics (and select_harmonic_frequency of every pulsed one) with one labelled snapshot each (the last stays live)."""
    runner = session.runner
    wavelengths = resolved_wavelengths(values)
    selected = _selected_physics(session)
    pulsed = [name for name, solver in runner.physics.items() if isinstance(solver, PulsedHarmonicSolver)
              and (not selected or name in selected)]
    harmonic, background = _solver_roles(runner.physics, HarmonicSolver, 'frequency-domain',
                                         'use a stationary study', stepped=pulsed, selected=selected)
    readers = [coupling.name for coupling in runner.couplings if _coupling_sources(coupling) & set(harmonic + pulsed)]
    if readers and values['sweep_method'] != 'direct':
        raise ValueError(f"sweep_method '{values['sweep_method']}' needs fixed materials over the sweep, but "
                         f"{', '.join(readers)} read(s) the harmonic solution (the coupled wavelength scan): use "
                         "sweep_method 'direct'")
    if readers:
        return _run_coupled_wavelengths(session, harmonic, background, pulsed, readers, wavelengths, values, emit,
                                        control, service)
    stage = _background_stage(
        session, background, harmonic + pulsed, values, emit, control, service,
        ('harmonic', 'such readers take the coupled wavelength scan (never reached)'),
        _frequency_domain_text(wavelengths, harmonic + [f'{name} (FDTD pulse)' for name in pulsed], background),
        [_PULSE_STAGE] * bool(pulsed) + [_WAVELENGTH_STAGE])
    stage.recorder.series_axis = 'wavelength'
    status, n_solved, pulse = stage.status, 0, None
    sweep_records = {}
    if status == 'completed' and pulsed:
        status, pulse = _run_harmonic_pulse(session, pulsed, wavelengths, values, stage.live,
                                            stage.stages.stage_emit(_PULSE_STAGE), control, service)
    if status == 'completed':
        n_solved, status = _solve_wavelengths(session, harmonic, wavelengths, stage.recorder, stage.live,
                                              stage.stages.stage_emit(_WAVELENGTH_STAGE), control, service,
                                              pulsed=pulsed, sweep=values, sweep_records=sweep_records)
    stage.live.update(final=True)
    # Only the solved ones: one snapshot each, so a cancel / timeout never lists a wavelength without its snapshot.
    record = {'status': status, 'ticks': n_solved, 'tick_unit': 'wavelength', 't_end': runner.t,
              'wavelengths': wavelengths[:n_solved], 'fixed_point': stage.fixed_point, 'harmonic_pulse': pulse,
              'derived_series': stage.recorder.derived_series()}
    if sweep_records:
        record['wavelength_sweep'] = sweep_records
    return record


def _run_coupled_wavelengths(session, harmonic, background, pulsed, readers, wavelengths, values, emit, control,
                             service):
    """frequency_domain with couplings reading a harmonic physics: per wavelength in list order (nothing reset, so
    each continues from the previous one) set omega of every harmonic physics and solve_stationary over every
    physics, then one labelled snapshot; summary fixed_point over all wavelengths + wavelength_fixed_points."""
    runner = session.runner
    if pulsed:
        raise ValueError(f"couplings {', '.join(readers)} read a harmonic physics, so every wavelength is a coupled "
                         f"stationary solve, which the time-stepped {', '.join(pulsed)} cannot join")
    for name in harmonic:
        omega_property = getattr(type(runner.physics[name]), 'omega', None)
        if not isinstance(omega_property, property) or omega_property.fset is None:
            raise ValueError(f"physics '{name}' cannot be solved inside a coupled wavelength scan (no settable omega)")
    runner.prepare()
    recorder = _SnapshotRecorder(session, emit, series_axis='wavelength')
    live = _LiveFeed(session, control, emit, values['live_update_hz'])
    emit(LogEvent('info', _frequency_domain_text(wavelengths, harmonic, background)
                  + f"; coupled through {', '.join(readers)}: each wavelength is a stationary fixed point of every "
                    'physics, continued from the previous wavelength in list order'))
    stage_emit = _StageProgress(emit, [_WAVELENGTH_STAGE]).stage_emit(_WAVELENGTH_STAGE)
    names, n_wavelengths, status, records = list(runner.physics), len(wavelengths), 'completed', []
    wall_start = run_clock()
    for index, wavelength in enumerate(wavelengths):
        if control.checkpoint_cancelled(service):
            status = 'cancelled'
            break
        label = wavelength_label(wavelength)
        for name in harmonic:
            runner.physics[name].omega = 2.0 * math.pi * C0 / wavelength
        point_emit = _fraction_share(stage_emit, index / n_wavelengths, 1.0 / n_wavelengths,
                                     prefix=f'{label} ({index + 1}/{n_wavelengths})')
        outcome = solve_stationary(session, names, values, point_emit, control, service, live=live,
                                   label=f'{label}: coupled solve', log_solves=index == 0)
        if outcome['status'] != 'completed':   # a cancel inside: this wavelength has no snapshot
            status = outcome['status']
            break
        if outcome['fixed_point'] is not None:
            records.append({'wavelength': float(wavelength), **outcome['fixed_point']})
        recorder.record(final=index == n_wavelengths - 1, label=label, wavelength=wavelength)
        live.update()
        if index == 0:
            wall = run_clock() - wall_start
            emit(LogEvent('info', f'first wavelength {_duration_text(wall)}, all {n_wavelengths} about '
                                  f'{_duration_text(wall * n_wavelengths)}'))
    live.update(final=True)
    n_solved = index + 1 if status == 'completed' else index
    fixed_point = None if not records else {
        'converged': all(record['converged'] for record in records),
        'iterations': max(record['iterations'] for record in records),
        'relative_change': max(record['relative_change'] for record in records), 'tolerance': values['tolerance']}
    return {'status': status, 'ticks': n_solved, 'tick_unit': 'wavelength', 't_end': runner.t,
            'wavelengths': wavelengths[:n_solved], 'fixed_point': fixed_point, 'wavelength_fixed_points': records, 'harmonic_pulse': None,
            'derived_series': recorder.derived_series()}


def _selected_physics(session) -> tuple:
    """StudySpec.solved_physics of the session's spec (() = the protocol decides which physics the study solves)."""
    selection = session.spec.study.solved_physics
    return tuple(selection) if isinstance(selection, list) else ()


def _solver_roles(physics, protocol, study_text, missing_remedy, stepped=(), selected=()):
    """(solved, background) physics names in runner order: solved ones satisfy the solver_hooks `protocol`
    (HarmonicSolver, ModeSolver) and, with `selected` (StudySpec.solved_physics), are listed there; `stepped` ones
    (harmonic FDTD) are neither; ValueError when no physics is solved or stepped, for a selected physics without the
    protocol, or for a background solver that steps in time (finite dt_limit)."""
    hooks = ', '.join(hook_names(protocol))
    if selected:
        unknown = [name for name in selected if name not in physics]
        refused = [name for name in selected if name in physics and name not in stepped
                   and not isinstance(physics[name], protocol)]
        if unknown or refused:
            problem = (f"names {', '.join(unknown)}, which the model does not have" if unknown else
                       f"lists {', '.join(refused)}, whose solver has no {hooks} solve of a {study_text} study")
            raise ValueError(f'StudySpec.solved_physics {problem}')
    solved = [name for name, solver in physics.items() if isinstance(solver, protocol)
              and (not selected or name in selected)]
    background = [name for name in physics if name not in solved and name not in stepped]
    if not solved and not stepped:
        raise ValueError(f"no physics has the {hooks} solve of a {study_text} study; physics: {', '.join(physics)}; "
                         f'{missing_remedy}')
    _refuse_stepping_background(physics, background, f'a {study_text} study', f' and has no {hooks}')
    return solved, background


def _refuse_stepping_background(physics, names, study_phrase, missing=''):
    """ValueError for the first of `names` whose solver steps in time (finite dt_limit): `study_phrase` (e.g. 'a
    thermal noise study') solves its background physics as stationary ones; `missing` ends the physics clause."""
    for name in names:
        dt_limit = physics[name].dt_limit()
        if math.isfinite(dt_limit):
            raise ValueError(f"physics '{name}' steps in time (dt_limit {dt_limit:.4g} s){missing}: {study_phrase} "
                             'solves it as a stationary background physics (use a time-dependent study, or a steady '
                             'mode of that physics)')


def _refuse_solution_readers(couplings, solved, kind, reason, allowed=()):
    """ValueError naming the first coupling that reads one of the `solved` physics (named `kind` in the message),
    `allowed` couplings (the feedback ones) excepted."""
    for coupling in couplings:
        read = sorted(_coupling_sources(coupling).intersection(solved))
        if getattr(coupling, 'joint_modes', False) and _coupling_targets(coupling) <= set(solved):
            continue                       # the eigen solve of its target reads it (CouplingType.joint_modes)
        if read and not any(coupling is other for other in allowed):
            raise ValueError(f"coupling '{coupling.name}' reads the {kind} physics {', '.join(read)}: {reason}")


def joint_order(couplings, solved) -> list:
    """The solved physics, sources of joint_modes couplings (schema.CouplingType) before their targets; ValueError when one of
    a pair is not solved."""
    pairs = [(coupling.source, coupling.target, coupling.name) for coupling in couplings
             if getattr(coupling, 'joint_modes', False)]
    for source, target, name in pairs:
        missing = [physics for physics in (source, target) if physics not in solved]
        if missing:
            raise ValueError(f"coupling '{name}' joins the modes of {source} and {target}: the study must solve both "
                             f"({', '.join(missing)} is left out of solved_physics)")
    sources = {source for source, _, _ in pairs}
    return [name for name in solved if name in sources] + [name for name in solved if name not in sources]


def joint_sources(couplings) -> frozenset:
    """Physics whose modes are unknowns of another one's (CouplingType.joint_modes): their own modes no longer exist beside the
    joint ones, so nothing that counts modes may count them too."""
    return frozenset(coupling.source for coupling in couplings if getattr(coupling, 'joint_modes', False))


def join_modes(name, solver, physics, emit) -> None:
    """Hand a JointModeSolver the modes its joint_modes coupling joins to its own, right before its eigen solve; its messages
    to the log."""
    if isinstance(solver, JointModeSolver):
        for level, text in solver.join_modes(physics):
            emit(LogEvent(level, f'{name}: {text}'))


def _feedback_couplings(couplings, solved, background):
    """Runner couplings reading a `solved` physics and writing background physics only (StudyType.solution_feedback);
    a DynamicMaterialUpdate (writes every physics) never is one."""
    solved, background = frozenset(solved), frozenset(background)
    return [coupling for coupling in couplings if _coupling_sources(coupling) & solved
            and _coupling_targets(coupling) and _coupling_targets(coupling) <= background]


def _apply_background_couplings(runner, background):
    """apply_now, in runner order, every coupling reading only background physics that is not part of their fixed
    point (it writes a harmonic physics: thermo-optic, field transfer)."""
    background = frozenset(background)
    for coupling in runner.couplings:
        if _coupling_sources(coupling) <= background and not _coupling_physics(coupling) <= background:
            with coupling_span(coupling):
                coupling.apply_now(runner.physics)


@dataclass
class _BackgroundStage:
    """State _background_stage hands its study run: background status / fixed_point, snapshot recorder, live feed and
    the run's _StageProgress."""
    status: str
    fixed_point: dict | None
    recorder: object
    live: object
    stages: object


def _background_stage(session, background, solved, values, emit, control, service, refused, intro, stage_names,
                      feedback=()):
    """Shared start of every study with a stationary background (StudyType.background_study): refuse couplings
    reading the solved physics (refused = (kind, reason); `feedback` couplings excepted, which then apply in the
    background solve with the solved physics as inputs), runner.prepare, recorder, live feed, the intro log line,
    stages ([_BACKGROUND_STAGE] with a background + stage_names), the background fixed point, then (completed) the
    background couplings once."""
    runner = session.runner
    _refuse_solution_readers(runner.couplings, solved, *refused, allowed=feedback)
    runner.prepare()
    recorder = _SnapshotRecorder(session, emit)
    recorder.fixed_physics = frozenset(background)   # solved once below; feedback rounds end before any snapshot
    live = _LiveFeed(session, control, emit, values['live_update_hz'])
    emit(LogEvent('info', intro))
    stages = _StageProgress(emit, [_BACKGROUND_STAGE] * bool(background) + list(stage_names))
    status, fixed_point = 'completed', None
    if background:
        outcome = solve_stationary(session, background, values, stages.stage_emit(_BACKGROUND_STAGE), control,
                                   service, live=live, label='Background stationary solve',
                                   inputs=solved if feedback else ())
        status, fixed_point = outcome['status'], outcome['fixed_point']
    if status == 'completed':
        _apply_background_couplings(runner, background)
    return _BackgroundStage(status, fixed_point, recorder, live, stages)


def _solve_static_states(runner, solved, with_loads, emit):
    """solve_static_state(with_loads) of every solved PrestressSolver that is prestressed (stress stiffening: K_sigma
    of that state joins its pencils), after the background stage; one info line each."""
    for name in solved:
        solver = runner.physics[name]
        if isinstance(solver, PrestressSolver) and solver.prestressed:
            with run_times.work(name, 'static state'):
                text = solver.solve_static_state(with_loads)
            emit(LogEvent('info', f'{name}: {text}'))


def _clamped_fraction(event) -> float:
    """A Progress event's fraction clamped to [0, 1] (0 when not finite)."""
    return min(max(event.fraction, 0.0), 1.0) if math.isfinite(event.fraction) else 0.0


def _fraction_share(emit, start, share, prefix=''):
    """emit re-scaling each Progress fraction f to start + share f (one part of a stage); a prefix leads its message
    ('<prefix>: <message>')."""
    def scaled(event):
        if isinstance(event, Progress):
            fraction = _clamped_fraction(event)
            message = f'{prefix}: {event.message}' if prefix else event.message
            event = replace(event, fraction=start + share * fraction, message=message, counted=())
        emit(event)
    return scaled


def _feedback_rounds(session, background, solved, feedback, values, solve, emit, control, service, live):
    """Rounds of background solve (solved physics as inputs) + background couplings + solve(emit) -> status until the
    primary fields change by <= tolerance (StudyType.solution_feedback; model sub file) -> (status, record)."""
    runner = session.runner
    background_set, solved_set = frozenset(background), frozenset(solved)
    # a DynamicMaterialUpdate writes every physics, so one reading background physics feeds the solved ones too
    loop_back = any(_coupling_sources(coupling) & background_set
                    and (not _coupling_targets(coupling) or _coupling_targets(coupling) & solved_set)
                    for coupling in runner.couplings)
    tolerance, max_rounds = values['tolerance'], values['feedback_rounds']
    names = [coupling.name for coupling in feedback]
    emit(LogEvent('info', f"Feedback of {', '.join(solved)} into {', '.join(background)} through {', '.join(names)}: "
                          + (f'up to {max_rounds} rounds of background and study solves (tolerance {tolerance:.1e})'
                             if loop_back else 'one more background solve (nothing feeds back into the study physics)')))
    monitor = _FixedPointMonitor(session, background_set | solved_set) if loop_back else None
    feedback_stream = IterationStream(
        'study/feedback', ', '.join([*background, *solved]),
        f"feeding {', '.join(solved)} back into {', '.join(background)} until both agree",
        'feedback rounds: the background solve, then the study solve',
        'largest relative change of the primary fields between rounds', tolerance=tolerance, solve_label='run')
    status, rounds, relative_change, history, growing, converged = 'completed', 0, math.nan, [], 0, False
    try:
        while rounds < max_rounds:
            control.checkpoint(service)
            start, share = rounds / max_rounds, 1.0 / max_rounds
            rounds += 1
            outcome = solve_stationary(session, background, values, _fraction_share(emit, start, 0.5 * share),
                                       control, service, live=live, label=f'Feedback round {rounds}: background solve',
                                       inputs=solved)
            status = outcome['status']
            if status != 'completed' or not loop_back:
                converged = status == 'completed'
                break
            _apply_background_couplings(runner, background)
            status = solve(_fraction_share(emit, start + 0.5 * share, 0.5 * share))
            if status != 'completed':
                break
            previous_change, relative_change = relative_change, monitor.relative_change()
            history.append(relative_change)
            iteration_record(feedback_stream, rounds, relative_change)
            emit(LogEvent('info', f'feedback round {rounds}: largest relative change of the primary fields '
                                  f'{relative_change:.3e} (tolerance {tolerance:.1e})'))
            if not math.isfinite(relative_change):
                raise RuntimeError(f'feedback round {rounds}: the fields became non-finite (NaN / inf); lower the '
                                   'source power or the coupling strength')
            growing = growing + 1 if rounds >= 4 and relative_change >= previous_change else 0
            if relative_change <= tolerance:
                converged = True
                break
            if growing >= _GROWTH_STOP_ITERATIONS:
                break
    except Cancelled:
        status = 'cancelled'
    if status == 'completed' and loop_back:
        if converged:
            emit(LogEvent('info', f'feedback converged after {rounds} round(s) (relative change {relative_change:.2e})'))
        else:
            reason = (f'the change did not decrease for {_GROWTH_STOP_ITERATIONS} rounds in a row'
                      if growing >= _GROWTH_STOP_ITERATIONS else f'feedback_rounds = {max_rounds} reached')
            emit(LogEvent('warning', f'feedback did not converge after {rounds} round(s): {reason} (relative change '
                                     f'{relative_change:.2e} > tolerance {tolerance:.1e}); the last round is stored'))
    return status, {'couplings': names, 'rounds': rounds, 'converged': converged,
                    'relative_change': None if monitor is None else relative_change, 'tolerance': tolerance,
                    'history': history}


def _solve_wavelengths(session, harmonic, wavelengths, recorder, live, emit, control, service, pulsed=(), sweep=None,
                       sweep_records=None):
    """_solve_wavelength_list between plan_harmonic_frequencies(omegas) and (): physics with that hook (FDFD
    line-block wavelength batches) learn the solve order first. sweep: the study values; sweep_method 'reduced' starts
    every harmonic physics' reduced basis first (ValueError for one without ReducedWavelengthSolver) and finishes it
    after the loop, its record into sweep_records[name] (logged)."""
    method = 'direct' if sweep is None else sweep['sweep_method']
    reduced = {}
    if method == 'reduced':
        for name in harmonic:
            solver = session.runner.physics[name]
            if not isinstance(solver, ReducedWavelengthSolver):
                raise ValueError(f"physics '{name}' ({type(solver).__name__}) has no reduced wavelength sweep: use "
                                 "sweep_method 'direct'")
            reduced[name] = solver
    planners = [session.runner.physics[name] for name in harmonic
                if isinstance(session.runner.physics[name], HarmonicFrequencyPlanner)]
    try:
        for solver in reduced.values():   # before the plans: a reduced sweep keeps no wavelength batches
            solver.start_reduced_wavelengths(sweep['rom_tolerance'], sweep['rom_max_basis'])
        for solver in planners:
            solver.plan_harmonic_frequencies([2.0 * math.pi * C0 / wavelength for wavelength in wavelengths])
        return _solve_wavelength_list(session, harmonic, wavelengths, recorder, live, emit, control, service, pulsed)
    finally:
        for solver in planners:
            solver.plan_harmonic_frequencies(())
        for name, solver in reduced.items():
            record = solver.finish_reduced_wavelengths()
            if not record:   # never started (an earlier start raised)
                continue
            if sweep_records is not None:
                sweep_records[name] = record
            emit(LogEvent('info', f"{name}: reduced wavelength sweep: {record['reduced_solves']} reduced, "
                                  f"{record['exact_solves']} exact solves ({record['rejected_tries']} rejected tries, "
                                  f"{record['restarts']} basis restarts), worst accepted relative residual "
                                  f"{record['worst_accepted_residual']:.2g} (tolerance {record['tolerance']:.2g})"))


def _solve_wavelength_list(session, harmonic, wavelengths, recorder, live, emit, control, service, pulsed):
    """solve_harmonic of every harmonic physics (select_harmonic_frequency of every pulsed one) per wavelength in list
    order with one labelled snapshot each (the last always stored) -> (wavelengths solved, status)."""
    runner = session.runner
    solvers = {name: runner.physics[name] for name in harmonic}
    pulsed_solvers = {name: runner.physics[name] for name in pulsed}
    solver_warnings = _SolverWarnings(solvers, emit)
    n_wavelengths = len(wavelengths)
    wall_start = run_clock()
    for index, wavelength in enumerate(wavelengths):
        if control.checkpoint_cancelled(service):
            return index, 'cancelled'
        label = wavelength_label(wavelength)
        # Before the solve too: one factorisation can take minutes, and cancel acts only between wavelengths.
        emit(_count_progress(runner, index / n_wavelengths, index, wall_start,
                             f"Solving {', '.join(harmonic + list(pulsed))} at {label} ({index + 1}/{n_wavelengths}); "
                             'stopping waits for this solve', 'wavelength',
                             counted=(index, n_wavelengths, 'wavelengths')))
        for name, solver in pulsed_solvers.items():
            _select(session, name, solver, _select_harmonic_frequency, index)
        for name, solver in solvers.items():
            omega = 2.0 * math.pi * C0 / wavelength
            runner.follow_omega(name, omega)
            with run_times.work(name):
                solver.solve_harmonic(omega)
        recorder.record(final=index == n_wavelengths - 1, label=label, wavelength=wavelength,
                        selections={name: (_select_harmonic_frequency, index) for name in pulsed_solvers})
        live.update()
        solver_warnings.check()
        wall = run_clock() - wall_start
        if index == 0:
            _log_solve_summaries(solvers, emit, f'; first wavelength {_duration_text(wall)}, all {n_wavelengths} '
                                                f'about {_duration_text(wall * n_wavelengths)}')
        emit(_count_progress(runner, (index + 1) / n_wavelengths, index + 1, wall_start,
                             f'{label} ({index + 1}/{n_wavelengths})', 'wavelength',
                             counted=(index + 1, n_wavelengths, 'wavelengths')))
    return n_wavelengths, 'completed'


def _run_harmonic_pulse(session, pulsed, wavelengths, values, live, emit, control, service):
    """Pulsed stage of a frequency_domain study: attach_harmonic at the study wavelengths to every time-stepped physics,
    step only them (no coupling reads them; background physics stay frozen) until their window field energy fell below
    auto_shutoff x its peak after the sources ended, or max_duration (warning); then normalise -> (status, pulse record
    {steps, simulated_time, stop_reason 'decayed' | 'max_duration' | 'cancelled', final_energy_ratio, source_end})."""
    runner = session.runner
    solvers = {name: runner.physics[name] for name in pulsed}
    frequencies = [C0 / wavelength for wavelength in wavelengths]
    accumulators = {}
    for name, solver in solvers.items():
        with run_times.work(name, 'prepare the pulse'):
            accumulators[name] = solver.attach_harmonic(frequencies)
    dt = runner.dt_sync
    schedule = [(solver, runner.strides[name], runner.strides[name] * dt) for name, solver in solvers.items()]
    # all at stride 1: each pulsed solver takes the chunk in one call (advance_ticks: multi-step graphs; the frozen
    # physics and couplings do not step here, so nothing runs between their ticks)
    uncoupled = all(stride == 1 for _, stride, _ in schedule)
    source_end = max(accumulator.source_end for accumulator in accumulators.values())
    auto_shutoff, max_duration = values['auto_shutoff'], values['max_duration']
    t_start, tick_start = runner.t, runner.tick
    solver_warnings = _SolverWarnings(solvers, emit)
    emit(LogEvent('info', f"Harmonic FDTD pulse of {', '.join(pulsed)}: steps of {dt:.4g} s until the field energy "
                          f'falls below {auto_shutoff:.3g} of its peak after the sources end ({source_end:.4g} s), at '
                          f'most {max_duration:.4g} s'))
    clock, stop = _PulseClock(source_end, max_duration, dt, auto_shutoff), None
    iteration_stream = IterationStream(
        'study/harmonic_pulse', ', '.join(pulsed),
        'running the pulse until it has left the model (its ring-down gives every wavelength at once)',
        'harmonic FDTD: time stepping with a running Fourier transform',
        'field energy in the window / its peak (the run stops below the dashed level once the sources ended)',
        tolerance=auto_shutoff, x_kind='time', solve_label='pulse')
    wall_start = run_clock()
    try:
        while stop is None:
            control.checkpoint(service)
            chunk_start = time.perf_counter()
            n_ticks = clock.next_chunk()
            if uncoupled:
                runner.advance_uncoupled(tuple(solvers.values()), n_ticks, dt)
            else:
                with LoopTimes([entry[:2] for entry in schedule]) as times:
                    timed_schedule = [(*entry, times.of(entry[0])) for entry in schedule]
                    for _ in range(n_ticks):
                        tick, t = runner.tick, runner.t
                        for solver, stride, span, timed in timed_schedule:
                            if tick % stride == 0:
                                with timed:
                                    solver.step(t, span)
                        runner.t, runner.tick = t + dt, tick + 1
                    times.ticks(n_ticks)
            elapsed = runner.t - t_start
            if clock.advanced(n_ticks):   # one host sync per chunk: the energy reduction, else a plain wait
                energy = 0.0
                for name, accumulator in accumulators.items():
                    with run_times.work(name, 'energy check'):
                        energy += float(accumulator.field_energy(solvers[name]))
                if not math.isfinite(energy):
                    raise RuntimeError(f'harmonic FDTD pulse: the field energy became non-finite at t = '
                                       f'{runner.t:.4g} s (unstable time step or material data)')
                clock.tested(energy)
                iteration_record(iteration_stream, elapsed, clock.energy_ratio)
                stop = clock.stop
            else:
                session.domain.backend.synchronize()
            park_probe_rows()   # after that sync: long traces wait on the host
            clock.timed(n_ticks, time.perf_counter() - chunk_start)
            time.sleep(0)   # hand the GIL to the GUI thread (any positive sleep lasts >= ~1.4 ms on Windows)
            wall = run_clock() - wall_start
            ticks = runner.tick - tick_start
            emit(Progress(min(elapsed / max_duration, 1.0), runner.t, t_start + max_duration, runner.tick, wall,
                          ticks / wall if wall > 0.0 else 0.0,
                          f"Pulse of {', '.join(pulsed)}: t = {elapsed * 1e15:.1f} fs, {clock.text}"))
            live.update()
            solver_warnings.check()
    except Cancelled:
        stop = 'cancelled'
    energy_ratio = 1.0 if clock.energy_ratio is None else clock.energy_ratio   # cancelled before the first test
    pulse = {'steps': runner.tick - tick_start, 'simulated_time': runner.t - t_start, 'stop_reason': stop,
             'final_energy_ratio': energy_ratio, 'source_end': source_end}
    if stop == 'cancelled':
        return 'cancelled', pulse
    text = (f'Harmonic FDTD pulse: {runner.tick - tick_start} steps, {runner.t - t_start:.4g} s, field energy '
            f'{energy_ratio:.2e} of its peak')
    if stop == 'max_duration':
        emit(LogEvent('warning', f'{text}; max_duration {max_duration:.4g} s ended the pulse before the energy fell '
                                 f'below auto_shutoff {auto_shutoff:.3g}, so the harmonic fields miss the rest of the '
                                 'ring-down (raise max_duration)'))
    else:
        emit(LogEvent('info', text))
    for name, accumulator in accumulators.items():
        with run_times.work(name, 'harmonic fields'):
            messages = accumulator.normalize(solvers[name])
        for message in messages:
            emit(LogEvent('warning', message))
    return 'completed', pulse


def _frequency_domain_text(wavelengths, harmonic, background):
    """Start-of-study log line: wavelength count and range, harmonic and background physics."""
    nanometres = [wavelength * 1e9 for wavelength in wavelengths]
    span = (f'{nanometres[0]:.4g} nm' if len(nanometres) == 1
            else f'{min(nanometres):.4g}-{max(nanometres):.4g} nm')
    return (f"Frequency-domain study: {len(wavelengths)} wavelength(s), {span}; harmonic physics "
            f"{', '.join(harmonic)}; background physics {', '.join(background) or 'none'}")


def _share_followed_modes(session, followed_modes):
    """Give the solvers that follow a mode by its field (optional hook follow_modes_in(store, key, value_of)) the
    study's store: every build of a sweep goes on from the fields found before."""
    for name, solver in session.runner.physics.items():
        attach = getattr(solver, 'follow_modes_in', None)
        if attach is not None:
            attach(followed_modes, name, lambda: None if session.sweep_point is None else session.sweep_point[1])


def _run_mode_analysis(session, values, emit, control, service):
    """Background physics to a stationary fixed point, background -> mode couplings once, solve_modes() of every mode
    physics, then one labelled snapshot per mode number; each mode physics keeps its mode_index mode live."""
    runner = session.runner
    mode_physics, background = _solver_roles(runner.physics, ModeSolver, 'mode analysis',
                                             'add an em_modes physics', selected=_selected_physics(session))
    stage = _background_stage(
        session, background, mode_physics, values, emit, control, service,
        ('mode', 'a mode analysis feeds no mode solution back into other physics'),
        f"Mode analysis: mode physics {', '.join(mode_physics)}; background physics {', '.join(background) or 'none'}",
        [_MODE_STAGE])
    status, n_modes = stage.status, 0
    if status == 'completed':
        status, n_modes = _solve_mode_snapshots(session, mode_physics, stage.recorder, stage.live,
                                                stage.stages.stage_emit(_MODE_STAGE), control, service)
    stage.live.update(final=True)
    return {'status': status, 'ticks': n_modes, 'tick_unit': 'mode', 't_end': runner.t,
            'fixed_point': stage.fixed_point, 'n_modes': n_modes}


def _solve_mode_snapshots(session, mode_physics, recorder, live, emit, control, service, final_last=True):
    """_numbered_snapshots of the modes: solve_modes() of every mode physics, one snapshot per mode number labelled
    'mode k: n_eff = ...', then mode_index selected again -> (status, largest mode count)."""
    def solve(name, solver):
        count = solver.solve_modes()
        _log_solve_summaries({name: solver}, emit, '')
        return [solver.n_eff_text(number) for number in range(1, count + 1)]

    def reselect(solver, count):
        solver.select_mode(solver.mode_index)
        return solver.mode_index

    return _numbered_snapshots(session, mode_physics, solve, lambda solver, number: solver.select_mode(number),
                               reselect, 'mode', 'mode solve', recorder, live, emit, control, service,
                               final_last=final_last, solve_phase=EIGEN_SOLVE_PHASE, mode_shapes=True)


def _numbered_snapshots(session, names, solve, select, reselect, noun, tick_unit, recorder, live, emit, control,
                        service, final_last=True, solve_phase=None, select_phase=None, mode_shapes=False):
    """solve(name, solver) of every named physics -> its numbered solutions' label texts (cancel checks between
    solves, and inside those of an EigenProgressSolver; measured as run phase solve_phase, each
    select as select_phase: measured_phase), then per number k one
    snapshot labelled '<noun> k: <text>' (several physics: '<name> <text>' joined;
    mirror faces add their parity, '<noun> k [x_lo symmetric]: ...') after select(solver, k) of each physics with a
    k-th solution, the fields of the others NaN (they hold another number); the last final unless final_last is
    False; then reselect(solver, count) -> the number left selected (None: none), whose snapshot is flagged live when
    every physics left the same one (final_last False: a later snapshot holds the live state) -> (status, largest
    count). mode_shapes: the solutions are eigenmodes, whose fields are shapes of a given scale (Session.
    show_mode_of)."""
    runner = session.runner
    solvers = {name: runner.physics[name] for name in names}
    solver_warnings = _SolverWarnings(solvers, emit)
    wall_start = run_clock()
    parity = parity_tag(session.spec, names)
    parity_text = f' [{parity}]' if parity else ''
    texts = {}
    for index, (name, solver) in enumerate(solvers.items()):
        if control.checkpoint_cancelled(service):
            return 'cancelled', 0
        reports = isinstance(solver, EigenProgressSolver)
        waits = '' if reports else '; stopping waits for this solve'
        emit(_count_progress(runner, index / len(solvers), index, wall_start,
                             f'Solving the {noun}s of {_physics_text(session, name)}{waits}', tick_unit))

        def progress(fraction, text, index=index, physics_text=_physics_text(session, name)):
            emit(_count_progress(runner, (index + fraction) / len(solvers), index, wall_start,
                                 f'{physics_text}: {text}', tick_unit))
            control.checkpoint(service)   # raises Cancelled
        try:
            if reports:
                solver.report_eigen_progress(progress)
            with measured_phase(session, name, solve_phase), run_times.work(name, f'{noun}s'):
                texts[name] = solve(name, solver)
        except Cancelled:
            return 'cancelled', 0
        finally:
            if reports:
                solver.report_eigen_progress(None)
        solver_warnings.check()
    count = max((len(entries) for entries in texts.values()), default=0)
    if count == 0:
        emit(LogEvent('warning', f'no {noun} was found; no {noun} snapshot was stored'))
    stored = {}   # number -> its Snapshot (the recorder skips them once full)
    for number in range(1, count + 1):
        parts, blank, selections = [], set(), {}
        for name, solver in solvers.items():
            if number <= len(texts[name]):
                _select(session, name, solver, select, number, select_phase)
                if mode_shapes:
                    session.show_mode_of(name)
                selections[name] = (select, number)
                text = texts[name][number - 1]
                parts.append(text if len(solvers) == 1 else f'{name} {text}')
            else:
                blank.add(name)
        n_stored = len(session.snapshots)
        recorder.record(final=final_last and number == count,
                        label=f"{noun} {number}{parity_text}: {', '.join(parts)}", blank_physics=blank,
                        selections=selections)
        if len(session.snapshots) > n_stored:
            stored[number] = session.snapshots[-1]
        live.update()
    live_numbers = set()
    for name, solver in solvers.items():
        live_number = reselect(solver, len(texts[name]))
        live_numbers.add(live_number)
        if live_number is None:
            session.live_selections.pop(name, None)
        else:
            session.live_selections[name] = SelectedSolution(select, live_number)
    if final_last and len(live_numbers) == 1 and (live_number := live_numbers.pop()) in stored:
        stored[live_number].live = True
    emit(_count_progress(runner, 1.0, len(solvers), wall_start, f'{count} {noun}(s) found', tick_unit))
    return 'completed', count


def _select(session, name, solver, select, key, phase=None):
    """select(solver, key) of physics `name` (measured as run phase `phase` when given), noted as its live selection
    (Session.live_selections: a snapshot read of another selection shows this one again afterwards)."""
    with measured_phase(session, name, phase), run_times.work(name, 'show a solution'):
        select(solver, key)
    session.live_selections[name] = SelectedSolution(select, key)


@contextmanager
def measured_phase(session, name, phase):
    """Measure the block as run phase `phase` of physics `name` (core.memory_estimate.*_PHASE, the estimators' name of
    the same arrays) into session.phase_memory: the pool's growth (gpu_memory.phase_end: measured), the free chunk
    remainders it may have reused unseen and cuDSS's reported bytes, each the largest of every entry. Nothing on the
    cpu backend, without a pool baseline or phase None."""
    if phase is None or session.pool_baseline_bytes is None or session.domain.backend.name == 'cpu':
        yield
        return
    pool_mark, external_mark = gpu_memory.phase_start(), cudss_factor.external_phase_start()
    try:
        yield
    finally:
        growth, unseen = gpu_memory.phase_end(pool_mark)
        external = cudss_factor.external_phase_end(external_mark)
    record = session.phase_memory.setdefault(name, {}).setdefault(
        phase, {'measured_bytes': 0, 'unseen_bytes': 0, 'reported_external_bytes': 0, 'entries': 0})
    record['measured_bytes'] = max(record['measured_bytes'], int(growth))
    record['unseen_bytes'] = max(record['unseen_bytes'], int(unseen))
    record['reported_external_bytes'] = max(record['reported_external_bytes'], int(external))
    record['entries'] += 1


def _select_harmonic_frequency(solver, index):
    solver.select_harmonic_frequency(index)


def _mesh_kind_of(spec, physics):
    """Mesh kind of a physics' MeshSpec, None when it does not resolve (validate reports it elsewhere)."""
    try:
        return spec.mesh_of(physics).kind
    except KeyError:
        return None


def _validate_frequency_domain(vctx, values):
    """Error for a wavelength range that does not increase (equal ends only with n_wavelengths = 1) unless an explicit
    wavelength list replaces it; errors for a sweep_method a solved physics' type does not list in
    wavelength_sweep_methods."""
    issues = [] if values['wavelengths'] else wavelength_range_issues(values, ('study',))
    method = values['sweep_method']
    if method != 'direct':
        for physics, physics_type in _study_solved_types(vctx, FREQUENCY_DOMAIN_STUDY):
            if method not in physics_type.wavelength_sweep_methods:
                issues.append(Issue('error', ('study',), f"sweep_method '{method}': physics '{physics.name}' "
                                                         f"({physics_type.label}) supports "
                                                         f"{', '.join(physics_type.wavelength_sweep_methods)} only; "
                                                         "use sweep_method 'direct'"))
            elif _mesh_kind_of(vctx.spec, physics) not in physics_type.wavelength_sweep_grids:
                issues.append(Issue('error', ('study',), f"sweep_method '{method}': physics '{physics.name}' runs on "
                                                         f"a {_mesh_kind_of(vctx.spec, physics)} mesh; its reduced "
                                                         "sweep covers "
                                                         f"{' / '.join(physics_type.wavelength_sweep_grids)} meshes "
                                                         "only (use sweep_method 'direct')"))
    return issues


LIVE_UPDATE_PARAM = Param(
    'live_update_hz', 'float', 5.0, label='Live update rate', unit='Hz', min=0.0,
    help='Maximum rate of the GUI live field frames; 0 disables them. Never changes results (headless api.run sets 0).',
    tip='How often per second the field view refreshes while the study runs; 0 turns it off.\n\n'
        'Does not change the results.')


def no_live_output(spec) -> None:
    """LIVE_UPDATE_PARAM = 0 when the study type of spec has that param (nobody watches live frames headless)."""
    try:
        study_type = get_registry().study_type(spec.study.type)
    except KeyError:   # run_study reports the unknown study type
        return
    if isinstance(spec.study.settings, dict) and any(param.name == LIVE_UPDATE_PARAM.name
                                                     for param in study_type.params):
        spec.study.settings[LIVE_UPDATE_PARAM.name] = 0.0


_RELAXATION_PARAM = Param(
    'relaxation', 'float', 1.0, label='Coupling relaxation', unit='1', min=0.0, min_exclusive=True,
    tip='Fraction of each coupling update that is applied: 1 applies it fully.\n\n'
        'Below 1 calms a loop that oscillates, above 1 speeds up a slow one. Keep 1 unless convergence is poor.',
    help='Relaxation w of the loop-back couplings (those writing a physics solved earlier in the iteration, e.g. '
         'heat_em_thermo_optic in an FDFD + heat loop): each injects previous + w (new - previous); 1 = plain '
         'Picard. For loop gain g (ratio of successive relative changes, negative when alternating) w ~ 1/(1 - g): '
         'w > 1 speeds a slow monotone loop, w < 1 damps an oscillating one (a thermo-optic shift past a '
         'resonance); nothing cures a physical runaway (monotone g > 1). The change compared with the tolerance is '
         'divided by w. With anderson_depth > 0: the Anderson mixing parameter (change divided by w only when w < '
         '1).')
_WARM_START_PARAM = Param(
    'warm_start', 'bool', False, label='Sweep warm start',
    tip='In a parameter sweep, start each value from the previous solution to save time.\n\n'
        'A geometrically nonlinear solid starts its Newton solve from the displacement predicted from the previous '
        'two values, which cuts its iterations.\n\n'
        'Off makes every value independent and exactly reproducible, unless the sweep reuses one build: then each '
        'value still starts from the previous one.',
    help="Parameter sweeps only: start each value from the previous value's solution when the mesh is unchanged "
         '(heat T and Q, potential V and its source, magnetic potentials; couplings reading only these applied '
         'first). drift_diffusion ramps contact / gate voltages and generation from the previous converged state (an '
         'I-V sweep: about one continuation step per value). A geometrically nonlinear solid (solid_mechanics on '
         'triangles, solid_mechanics_3d on tetrahedra) starts Newton from the previous displacement, extrapolated '
         'linearly in the swept parameter (at most one step ahead), ramping load_steps from that state; a failed '
         'start falls back to the cold ramp. Results differ from a cold start within the tolerance; off, every value '
         'starts cold (T0, V = 0, u = 0) and is reproducible alone, except with SweepSpec.reuse_build: the kept '
         "heat, potential, magnetic, solid and drift_diffusion solvers start each value from the previous value's "
         'converged state either way (no extrapolation; a nonlinear model may stay on the previous solution branch).')
_PARITY_SECTORS_PARAM = Param(
    'parity_sectors', 'bool', False, label='Parity sectors',
    tip='Splits a mirror-symmetric model into its even and odd parts, solves each on the reduced domain and combines '
        'them.\n\n'
        'Use it for a source off the symmetry plane, or to sort modes and resonances into even and odd ones. Needs '
        'a symmetric or antisymmetric boundary; each part is one more run.',
    help="Run the study once per symmetric / antisymmetric combination of the model's k mirror faces (bc_<face> "
         'symmetric / antisymmetric or a membrane symmetry / antisymmetry feature; 2^k runs, each solving the drawn '
         'sources plus their images) and merge them; needs a mirror face. stationary / frequency_domain / '
         'time_dependent / frequency_response give the response of the drawn sources alone on the unfolded domain: '
         "per snapshot one combined snapshot (stationary: 'combined') with the mean of the unfolded sector fields of "
         'every linear signed stored field (|E|, intensities, losses, phases left out), then the sector snapshots '
         "'<label> [<sector>]'. Derived values: quadratic integrals / means (power, flux, absorbed power, intensity "
         'over regions symmetric about every mirror plane) as quadratic totals, mean / 2^k; linear ones the sector '
         'mean; feature-sourced ones from the combined feature results; anything else (max / min, mode volumes, '
         'phases, scalar outputs) NaN with a warning. Combined feature results (Results.sector_result(physics, '
         'feature, combined=True)): far_field (mean complex amplitude), flux_spectrum reaching every mirror plane '
         '(quadratic totals), membrane field_probe phasors, port / mode_projection guide modes (renumbered to the '
         'unfolded guide: a free mirror wall gives modes 2k - 1, a held one 2k). A membrane port mode on a guide '
         "ending on a mirror face is driven at twice its amplitude in its parity's sector only. Assumes a linear model "
         "(couplings see each sector's own field; validation warns). mode_analysis / eigenfrequency: every sector's "
         "modes or resonances labelled with their parity ('mode k [x_lo symmetric]: ...'); derived values NaN. "
         'Summary parity_sectors: labels, derived, results, combined_results, snapshot_sectors; the live state is the '
         'last sector. Sweeps: each value runs its sectors (cold starts); sweep derived = the combined values, sweep '
         "results the last sector's, sweep sector_derived per sector.")


def _parity_sector_issues(vctx, values):
    """parity_sectors: an error without a mirror face, a warning with enabled couplings (the combination assumes a
    linear model), else an info naming the sector runs (per sweep value with a sweep)."""
    if not values['parity_sectors']:
        return []
    faces = sorted(mirror_faces(vctx.spec))
    if not faces:
        return [Issue('error', ('study',), 'parity_sectors needs a mirror face: set a bc_<face> of the wave physics to '
                                           'symmetric or antisymmetric, or give a membrane a symmetry / antisymmetry '
                                           'face (the drawn half is then solved at every parity), or switch '
                                           'parity_sectors off')]
    try:
        labels = list(sector_specs(vctx.spec))
    except ValueError as exc:   # a mirror feature without the other sign (heat symmetry)
        return [Issue('error', ('study',), str(exc))]
    issues = []
    couplings = [coupling.name for coupling in vctx.spec.couplings if coupling.enabled]
    if couplings:
        issues.append(Issue('warning', ('study',), f"parity_sectors combines linear responses, but the enabled "
                                                   f"couplings {', '.join(couplings)} see each sector's own field: "
                                                   'combined values of physics they drive (e.g. Joule heat, a '
                                                   "thermo-optic shift) are not the drawn source's"))
    per_value = ' per sweep value' if vctx.spec.study.sweep is not None else ''
    issues.append(Issue('info', ('study',), f"parity_sectors: {2 ** len(faces)} sector runs{per_value} over the "
                                            f"mirror faces {', '.join(faces)} ({'; '.join(labels)})"))
    return issues


def _with_parity_sectors(validate=None):
    """StudyType.validate of a study offering parity_sectors: `validate` (if any) plus _parity_sector_issues."""
    def checked(vctx, values):
        return (list(validate(vctx, values)) if validate is not None else []) + _parity_sector_issues(vctx, values)
    return checked


_FEEDBACK_ROUNDS_PARAM = Param(
    'feedback_rounds', 'int', 20, label='Feedback rounds', min=1,
    help='Used when an enabled coupling reads a physics the study solves and writes a background physics (e.g. '
         'em_heat_joule from em_fdfd_nonlinear into heat): rounds of background solve (feedback couplings applied '
         'first) and study solve, until every primary field of these physics changes by at most the tolerance '
         'between rounds; a warning when not reached or when the change stops decreasing for 3 rounds (from round '
         '4); the last round is kept; no relaxation. Without a coupling back into the study physics one background '
         'solve follows the study solve. Typically 5-20.',
    tip='Largest number of rounds in which a coupled background physics (for example heat warmed by the light) and '
        'the main solve are repeated until they agree.\n\nUsed only when the main solution feeds a background physics.')


def _log_eigen_solve(session, name, eigen_solve, emit):
    """_log_modes of an EigenfrequencySolver's eigen solve, then one line per run about negative Qs (growing_modes) and
    a warning where the rounding of its SuperLU reaches a high Q."""
    from .growing_modes import growing_line
    _log_modes(name, eigen_solve, emit)
    line = growing_line(session, name, eigen_solve.resonances, _is_decay)
    if line is not None and (session.warning_log is None or session.warning_log.first(('growing', line[0]), ('growing', 'warning'))):
        emit(LogEvent(line[0], f"physics '{name}': {line[1]}"))
    quality = rounding.high_quality(_computed_qualities(eigen_solve.resonances))
    if quality and _ran_default_superlu(session, name, 'eigen'):
        runtime = session.context.solver_records[name]['eigen'].runtime
        _tell_rounding(session, name, rounding.quality_text(quality, 'eigen', runtime), emit)


def _log_modes(name, eigen_solve, emit) -> None:
    """Info line of an eigen solve's summary() (the result), one of what it searched completely (info 'searched_text', if
    any), then a '<name>: solver: ' line of how it was solved, which a short view can leave out by that mark, and a
    warning per info['warnings'] entry of physics `name`."""
    emit(LogEvent('info', f'{name}: {eigen_solve.summary()}'))
    if eigen_solve.info.get('searched_text'):
        emit(LogEvent('info', f"{name}: {eigen_solve.info['searched_text']}"))
    if hasattr(eigen_solve, 'solver_summary'):   # a small dense solve tells no details
        emit(LogEvent('info', f'{name}: solver: {eigen_solve.solver_summary()}'))
    for warning in eigen_solve.info['warnings']:
        emit(LogEvent('warning', f"physics '{name}': {warning}"))


def _computed_qualities(resonances) -> list:
    """The Qs a solve can tell from no decay, of the q_factor every resonance states (solver_hooks.EigenfrequencySolver;
    None: it has no Q): below the q_limit the solve gives (em; q_factor = q_limit is a lower bound), else MAX_Q."""
    return [resonance.q_factor for resonance in resonances if resonance.q_factor is not None
            and _is_decay(resonance.q_factor, getattr(resonance, 'q_limit', math.nan))]


def _is_decay(quality, limit) -> bool:
    from .resonance_window import MAX_Q   # it imports this module
    return quality < (MAX_Q if math.isnan(limit) else limit)


def _ran_default_superlu(session, name, role) -> bool:
    built = session.context.solver_records.get(name, {}).get(role)
    return built is not None and rounding.default_superlu(built.runtime)


def _tell_rounding(session, name, text, emit) -> None:
    """A warning of solvers.rounding, one per run_study."""
    log = session.warning_log
    if log is not None and not log.first('rounding'):
        return
    emit(LogEvent('warning', f"physics '{name}': {text}"))


def _tell_driven_rounding(session, qualities, emit) -> None:
    """In a study of driven frequencies: the warning of solvers.rounding for a solve that was close to a resonance by
    its own residual, else for a high fitted Q among `qualities`."""
    if session.spec.study.type not in (FREQUENCY_DOMAIN_STUDY, FREQUENCY_RESPONSE_STUDY):
        return
    for name in session.physics:
        if not _ran_default_superlu(session, name, 'linear'):
            continue
        runtime, quality = session.context.solver_records[name]['linear'].runtime, rounding.high_quality(qualities)
        if runtime.superlu_residual > rounding.ERROR_LIMIT:
            _tell_rounding(session, name, rounding.closeness_text(runtime, quality), emit)
        elif quality:
            _tell_rounding(session, name, rounding.quality_text(quality, 'linear', runtime), emit)


def tell_unabsorbing_materials(session, name, resonances, emit) -> None:
    """Info line, once per run, where a resonance of the optical physics `name` has Q = inf or a lower bound (q_factor =
    q_limit): the materials without absorption in this model (solver.unabsorbing_materials)."""
    solver = session.physics[name]
    if (not isinstance(solver, AbsorptionReporter) or not solver.unabsorbing_materials
            or not any(math.isinf(resonance.q_factor) or resonance.q_factor == resonance.q_limit
                       for resonance in resonances)):
        return
    text = (f"Q is infinite or beyond the accuracy of the solve, and no absorption is given in this model for "
            f"{', '.join(solver.unabsorbing_materials)}: it would limit Q (sigma_e or a damped dispersion pole of the "
            'material adds it)')
    if session.warning_log is None:
        emit(LogEvent('info', f'{name}: {text}'))
    else:
        session.warning_log.tell('info', name, text)


def _reselect_first_resonance(solver, count):
    """_numbered_snapshots reselect of resonance studies: resonance 1 live again (None without any)."""
    if count:
        solver.select_resonance(1)
        return 1
    return None


def _scipy_issues(study_name, what_for) -> list:
    """[error at ('study',)] when scipy, which the study needs for what_for (e.g. 'host sparse factorisation'), is not
    installed; else []."""
    import importlib.util
    if importlib.util.find_spec('scipy') is not None:
        return []
    return [Issue('error', ('study',), f'the {study_name} study needs scipy ({what_for}), which is not installed: pip '
                                       'install scipy')]


def _study_solved_types(vctx, study_name):
    """Yield (PhysicsSpec, PhysicsType) of the registered physics whose type supports study_name and, with
    StudySpec.solved_physics a non-empty list, that it lists (the physics a study validator checks)."""
    selection = vctx.spec.study.solved_physics
    listed = selection if isinstance(selection, list) and selection else None
    for physics, physics_type in known_physics(vctx.spec, vctx.registry):
        if study_name in physics_type.supported_studies and (listed is None or physics.name in listed):
            yield physics, physics_type


def _frequency_range_issues(values) -> list:
    """[error] for a frequency range that does not increase (more than one frequency, no explicit list or window)."""
    if (around_resonance(values) or values['frequencies'] or values['frequency_stop'] > values['frequency_start']
            or values['n_frequencies'] <= 1):
        return []
    return [Issue('error', ('study',), f"frequency_stop {values['frequency_stop']:.6g} Hz must exceed frequency_start "
                                       f"{values['frequency_start']:.6g} Hz")]


def _fixed_point_params(scope, max_iterations_tip, tolerance_tip):
    """max_iterations, tolerance, relaxation, anderson_depth, warm_start, live_update_hz of a fixed-point study; scope
    prefixes the max_iterations, tolerance and anderson_depth helps."""
    return (
        Param('max_iterations', 'int', 50, label='Maximum coupling iterations', min=1, tip=max_iterations_tip,
              help=f'{scope}Gauss-Seidel iterations over the physics of a coupling loop (model order, each coupling '
                   'applied once its sources are solved); sinks (feeding no coupling back) are solved once '
                   'afterwards; no loop = a single pass. Typically 10-50. Warns when the tolerance is not reached; '
                   'stops early with a warning when the change has not decreased for 3 iterations (from iteration '
                   '4); non-finite fields fail the run.'),
        Param('tolerance', 'float', 1e-4, label='Relative tolerance', unit='1', min=0.0, min_exclusive=True,
              tip=tolerance_tip,
              help=f'{scope}Converged when every primary field of the loop physics changes by at most this fraction '
                   'of its range max|f| (heat T as its rise T - T0). The remaining error is about change * g / (1 - '
                   'g) for loop gain g (at g = 0.9, 1e-4 means ~1e-3); with anderson_depth about the change. '
                   'Typically 1e-4.'),
        _RELAXATION_PARAM,
        Param('anderson_depth', 'int', 0, label='Coupling acceleration depth', min=0,
              tip='Number of earlier rounds combined to speed up a slowly converging loop; 0 switches it off.\n\n'
                  'Use it when the coupled physics creep toward their steady state over many rounds. It can also '
                  'settle on an unstable or unphysical state (a runaway, the unstable branch of a bistable loop) '
                  'that the plain rounds would expose, so keep 0 there.',
              help=f'{scope}Anderson acceleration of the loop-back couplings (Walker-Ni, depth m, mixing parameter = '
                   'relaxation): before each sweep every loop-back value becomes the least-squares combination of '
                   'the last m iterates and changes (host float64, ~3 m + 3 copies per value); 0 = plain relaxation. '
                   'A monotone loop of gain g needs ~ln(tolerance)/ln(g) Picard iterations (~120 at g = 0.9, 1e-6), '
                   'far fewer accelerated. It can converge to fixed points Picard cannot reach (an unstable bistable '
                   'branch, an unphysical one past a runaway), so it is opt-in. Typically 3-5.'),
        _WARM_START_PARAM,
        LIVE_UPDATE_PARAM,
    )


_TIME_DEPENDENT_PARAMS = (
    Param('duration', 'float', 100e-15, label='Duration', unit='s', min=0.0, min_exclusive=True,
          tip='Simulated time span.\n\n'
              'Light pulses need about 100 to 1000 femtoseconds (1e-13 to 1e-12 s); transient heat needs milliseconds '
              'to seconds.',
          help='The run stops at the tick nearest the duration. EM: typically 100-1000 fs, the pulse (2*t0 = '
               '9/(pi*bandwidth*f0); ricker 8/f0) plus transit and ring-down (validation warns when it ends before '
               'the longest pulse, plus the domain diagonal * n_max / C0 with a flux, DFT, mode or far-field '
               'monitor); transient heat: ms to s.'),
    Param('output_interval', 'float', 0.0, label='Output interval', unit='s', min=0.0,
          tip="Simulated time between stored field snapshots; 0 spreads 'Number of snapshots' over the duration.",
          help='Between snapshots of the stored fields, from t = 0; 0 = n_snapshots evenly spaced. Intermediate '
               'snapshots stop past 1 GB; the final state is always stored.'),
    Param('n_snapshots', 'int', 20, label='Number of snapshots', min=1,
          tip="Stored field snapshots, evenly spaced from the start to the end; 1 stores only the final state.\n\n"
              "Used when 'Output interval' is 0.",
          help='With output_interval 0: snapshots at t = 0, duration / (n_snapshots - 1), ..., the final state (1 = '
               'final only). Headless self-test runs store only the final state unless the model sets '
               'output_interval or n_snapshots (selftest examples: unless an analytic curve reads a snapshot).'),
    LIVE_UPDATE_PARAM,
    _PARITY_SECTORS_PARAM,
    STAGES_PARAM,
)
def _background_fixed_point_params(gui_before):
    """_fixed_point_params of a study's background fixed point over the background physics only, run before
    `gui_before` (tips), e.g. 'the modes are computed'; the helps are the same in every study (describe shares
    them)."""
    return _fixed_point_params(
        'Background fixed point before the study solve, background physics only (unused without them): ',
        max_iterations_tip=f'Largest number of rounds for the steady heat or current solve before {gui_before}, when '
                           'those physics are coupled.\n\n10 to 50 is typical.',
        tolerance_tip=f'Convergence of the steady heat or current solve before {gui_before}: it stops when no field '
                      'changes between rounds by more than this fraction.\n\n1e-4 is typical.')


_STATIONARY_PARAMS = _fixed_point_params(
    '',
    max_iterations_tip='Largest number of rounds of solving the coupled physics in turn.\n\n'
                       "10 to 50 is typical. A warning is logged when 'Relative tolerance' is not reached.",
    tolerance_tip='The coupled physics count as converged when no field changes between rounds by more than this '
                  'fraction of its largest value.\n\n1e-4 is typical.') + (_PARITY_SECTORS_PARAM,)
_FREQUENCY_DOMAIN_PARAMS = (
    Param('wavelength_start', 'float', 1.5e-6, label='Start wavelength', unit='m', min=0.0, min_exclusive=True,
          tip='First vacuum wavelength of the range, in metres (1.5e-6 for 1500 nm).\n\n'
              "The study wavelengths replace the 'Wavelength' set in the wave physics.",
          help='Range used when wavelengths is null or empty: n_wavelengths wavelengths from wavelength_start to '
               'wavelength_stop, in that order; they override the wavelength setting of every FDFD physics. '
               'Typically 0.4e-6 to 2e-6.'),
    Param('wavelength_stop', 'float', 1.6e-6, label='Stop wavelength', unit='m', min=0.0, min_exclusive=True,
          tip="Last vacuum wavelength of the range, in metres (1.6e-6 for 1600 nm). Must be larger than 'Start "
              "wavelength'.",
          help='Must exceed wavelength_start (equal allowed with n_wavelengths = 1).'),
    Param('n_wavelengths', 'int', 11, label='Number of wavelengths', min=1,
          tip='Wavelengths evenly spaced from start to stop; 1 solves only the middle one.\n\n'
              'Each wavelength costs one full solve.',
          help='Spaced linearly in wavelength (not frequency); 1 solves the centre. Each costs one assembly, '
               'factorisation and solve per FDFD physics (harmonic FDTD: one DFT update per sample and 8 / 24 B of '
               'GPU memory per window cell).'),
    Param('wavelengths', 'float_list', None, label='Wavelength list', unit='m', min=0.0, min_exclusive=True,
          optional=True,
          tip='Vacuum wavelengths in metres, solved in this order.\n\n'
              "When filled, it replaces 'Start wavelength', 'Stop wavelength' and 'Number of wavelengths'.",
          help='Vacuum wavelengths solved in list order; a non-empty list overrides the range.'),
    Param('auto_shutoff', 'float', 1e-4, label='Pulse shutoff level', unit='1', min=0.0, min_exclusive=True,
          max=1.0,
          tip='Time-domain light only: the pulse run stops once the field energy has fallen to this fraction '
              'of its peak after the source pulse ended.\n\n'
              'Smaller is more accurate and takes longer; 1e-4 is typical, 1e-6 for precise comparisons.',
          help='em_fdtd_* only (harmonic FDTD): the pulse ends once t > 2 t0 and the EM energy over the window '
               '(tested at fixed steps, every 1/8 to 1/32 of the elapsed time) is at most auto_shutoff times its '
               'running peak, or at max_duration. The truncated ring-down errs the harmonic fields by roughly '
               'sqrt(auto_shutoff) times the ring-down share (more for slowly decaying resonances); 1e-6 '
               'for percent-level comparisons.'),
    Param('max_duration', 'float', 2e-12, label='Maximum pulse duration', unit='s', min=0.0, min_exclusive=True,
          tip='Time-domain light only: the longest simulated time of the pulse run; a warning is logged when it, '
              "not 'Pulse shutoff level', ends the run.",
          help='em_fdtd_* only: upper bound of the pulse time; ending before auto_shutoff logs a warning (high-Q '
               'resonances: raise it). Typical 1e-12 to 1e-11 s.'),
    Param('sweep_method', 'choice', 'direct', label='Sweep method', choices=WAVELENGTH_SWEEP_METHODS,
          choice_labels=(('direct', 'Direct (one solve per wavelength)'), ('reduced', 'Reduced basis')),
          help="'direct': one assembly, factorisation and solve per wavelength and FDFD physics. 'reduced' "
               '(em_fdfd_ez / em_fdfd_hz on tensor meshes, em_fdfd_3d on tetrahedra: there every right-hand side of a '
               'wavelength, sources and port excitations, must pass; '
               'solvers.reduced_basis): each wavelength is assembled (ports included), then '
               'solved by the minimal residual over the span of earlier exact solutions, accepted only when its '
               'relative residual ||b - A x|| / ||b|| is <= rom_tolerance, else solved exactly (one factorisation) '
               'and added to the basis; so every stored field meets the tolerance (field error up to cond(A) times '
               'it, near a resonance of quality Q about Q times). Pays where the factorisation dominates: large '
               'grids and smooth spectra of many wavelengths; summary wavelength_sweep {physics: exact_solves, '
               'reduced_solves, rejected_tries, restarts, worst_accepted_residual, ...}. Needs fixed materials over '
               'the sweep (no coupling reading the harmonic solution); every source and port is rebuilt per '
               'wavelength as in direct. Memory: (3 x rom_max_basis + 3) complex128 per grid cell on the run backend '
               '(em_fdfd_3d: per Nedelec unknown on the host; rom_max_basis >= the right-hand sides per wavelength).',
          tip='How the wavelengths are solved.\n\n'
              '- Direct: a full solve at every wavelength.\n'
              '- Reduced basis: wavelengths whose answer is already well described by earlier full solves are '
              'computed from them, much faster on large models; the others get a full solve. The accuracy is '
              'checked at every wavelength.'),
    Param('rom_tolerance', 'float', 1e-7, label='Reduced residual tolerance', unit='1', min=0.0, min_exclusive=True,
          max=0.1, visible_if=(('sweep_method', ('reduced',)),),
          help='Largest relative residual ||b - A x|| / ||b|| a reduced solution may have; typical 1e-6 to 1e-9 '
               '(cudss_mixed / *_mixed factors reach ~1e-10).',
          tip='Accuracy a reduced wavelength must reach; otherwise it gets a full solve. Smaller is more accurate '
              'but uses more full solves.'),
    Param('rom_max_basis', 'int', 20, label='Reduced basis size', min=2, max=200,
          visible_if=(('sweep_method', ('reduced',)),),
          help='Largest number of exact solutions kept; a full basis restarts from the next exact solution (a '
               'sequential sweep then follows the local band). Per tried wavelength O(cells x size^2) work.',
          tip='How many full solutions are kept to build the others from. More helps wide sweeps but costs memory '
              'and time per wavelength.'),
    *_background_fixed_point_params('the wavelengths'),
    _PARITY_SECTORS_PARAM,
)
_MODE_ANALYSIS_PARAMS = (*_background_fixed_point_params('the modes are computed'),
                         _PARITY_SECTORS_PARAM)


def _time_dependent_counts(values):
    """Run-time estimate counts (StudyType.time_counts): the simulated duration."""
    return {'duration': float(values['duration'])}


def _fixed_point_counts(values):
    """... of a fixed-point study: its iteration limit."""
    return {'fixed_point_limit': int(values['max_iterations'])}


def _frequency_domain_counts(values):
    """... of frequency_domain: wavelengths, the pulse limit of harmonic FDTD, the background iteration limit."""
    wavelengths = values.get('wavelengths') or []
    return {'harmonic_points': len(wavelengths) if wavelengths else int(values['n_wavelengths']),
            'max_duration': float(values['max_duration']), 'fixed_point_limit': int(values['max_iterations'])}


def _selftest_cases():
    """The model-layer and fem SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from ..fem.selftests import FEM_SELFTEST_CASES   # the fem package's cases
    from .selftests_3d_core import CORE_3D_SELFTEST_CASES
    from .selftests_adaptation import ADAPTATION_SELFTEST_CASES   # S7.7 refinement levels
    from .selftests_analytic import ANALYTIC_SELFTEST_CASES
    from .selftests_app import APP_SELFTEST_CASES   # ModelSpec.app (app builder)
    from .selftests_conformal import CONFORMAL_SELFTEST_CASES
    from .selftests_conformal_cuts import CONFORMAL_CUT_SELFTEST_CASES
    from .selftests_conformal_polar import CONFORMAL_POLAR_SELFTEST_CASES
    from .selftests_canvas_view import CANVAS_VIEW_SELFTEST_CASES   # app_state canvas view images / mesh views
    from .selftests_display import DISPLAY_SELFTEST_CASES   # display_reduce and its users
    from .selftests_diffusion_adjoint import DIFFUSION_ADJOINT_SELFTEST_CASES   # core.fv_adjoint, diffusion design
    from .selftests_estimation import ESTIMATION_SELFTEST_CASES   # StudySpec.estimation (parameter estimation)
    from .selftests_sampling import SAMPLING_SELFTEST_CASES   # StudySpec.parameter_study (samples, corners, yield)
    from .selftests_fab_layout import FAB_LAYOUT_SELFTEST_CASES   # fab exports: booleans, layouts, files
    from .selftests_film_page import FILM_PAGE_SELFTEST_CASES   # viz.film_viewer (no model run)
    from .selftests_layout_import import LAYOUT_IMPORT_SELFTEST_CASES   # fab imports: readers, model geometry
    from .selftests_layout_rules import LAYOUT_RULES_SELFTEST_CASES   # design rules of a layout
    from .selftests_geometry_3d import GEOMETRY_3D_SELFTEST_CASES
    from .selftests_geometry_array import GEOMETRY_ARRAY_SELFTEST_CASES
    from .selftests_geometry_spline import GEOMETRY_SPLINE_SELFTEST_CASES
    from .selftests_lithography import LITHOGRAPHY_SELFTEST_CASES   # printed shapes (no model run)
    from .selftests_interface import INTERFACE_SELFTEST_CASES
    from .selftests_line import LINE_SELFTEST_CASES
    from .selftests_mesh import MESH_SELFTEST_CASES
    from .selftests_method_compare import METHOD_COMPARE_SELFTEST_CASES   # method_compare (no model run)
    from .selftests_per_mesh import PER_MESH_SELFTEST_CASES   # Session / results per mesh
    from .selftests_picklable_errors import PICKLABLE_ERROR_SELFTEST_CASES   # every exception class (no model run)
    from .selftests_plane_wave import PLANE_WAVE_SELFTEST_CASES   # the plane_wave package (no model run)
    from .selftests_progress import PROGRESS_SELFTEST_CASES   # run_clock: progress across a pause
    from .selftests_run_times import RUN_TIMES_SELFTEST_CASES   # core.run_times: the record of where the time went
    from .selftests_run_compare import RUN_COMPARE_SELFTEST_CASES   # app_state.run_compare (browser Compare runs)
    from .selftests_quantum_noise import QUANTUM_NOISE_SELFTEST_CASES   # the quantum_noise study skeleton
    from .selftests_resonance_window import RESONANCE_WINDOW_SELFTEST_CASES   # frequency_range 'resonance' (no run)
    from .selftests_rcwa import RCWA_SELFTEST_CASES   # the rcwa package (no model run)
    from .selftests_snapshot_solutions import SNAPSHOT_SOLUTION_SELFTEST_CASES   # GUI snapshot solutions
    from .selftests_solve_flow_teaching import SOLVE_FLOW_TEACHING_SELFTEST_CASES   # solve flow equations / pictures
    from .selftests_subpixel import SUBPIXEL_SELFTEST_CASES
    from .selftests_surrogate import SURROGATE_SELFTEST_CASES   # surrogate models of parameter studies (no model run)
    from .selftests_sweep import SWEEP_SELFTEST_CASES
    from .selftests_symmetry_check import SYMMETRY_CHECK_SELFTEST_CASES
    from .selftests_unset_values import UNSET_VALUES_SELFTEST_CASES
    from .selftests_time import TIME_SELFTEST_CASES
    from .selftests_times_report import TIMES_REPORT_SELFTEST_CASES   # times_report: tables over many runs (no model run)
    return (*CORE_3D_SELFTEST_CASES, *GEOMETRY_3D_SELFTEST_CASES, *GEOMETRY_ARRAY_SELFTEST_CASES,
            *GEOMETRY_SPLINE_SELFTEST_CASES, *FILM_PAGE_SELFTEST_CASES,
            *ANALYTIC_SELFTEST_CASES, *MESH_SELFTEST_CASES,
            *SUBPIXEL_SELFTEST_CASES, *SYMMETRY_CHECK_SELFTEST_CASES, *UNSET_VALUES_SELFTEST_CASES,
            *CONFORMAL_SELFTEST_CASES, *CONFORMAL_CUT_SELFTEST_CASES, *CONFORMAL_POLAR_SELFTEST_CASES,
            *SWEEP_SELFTEST_CASES,
            *INTERFACE_SELFTEST_CASES, *LINE_SELFTEST_CASES, *TIME_SELFTEST_CASES, *FEM_SELFTEST_CASES,
            *ADAPTATION_SELFTEST_CASES, *PER_MESH_SELFTEST_CASES, *ESTIMATION_SELFTEST_CASES,
            *SAMPLING_SELFTEST_CASES, *SURROGATE_SELFTEST_CASES,
            *SNAPSHOT_SOLUTION_SELFTEST_CASES, *DIFFUSION_ADJOINT_SELFTEST_CASES, *DISPLAY_SELFTEST_CASES,
            *PROGRESS_SELFTEST_CASES, *CANVAS_VIEW_SELFTEST_CASES, *SOLVE_FLOW_TEACHING_SELFTEST_CASES,
            *RUN_TIMES_SELFTEST_CASES, *RUN_COMPARE_SELFTEST_CASES, *METHOD_COMPARE_SELFTEST_CASES,
            *TIMES_REPORT_SELFTEST_CASES, *LITHOGRAPHY_SELFTEST_CASES,
            *FAB_LAYOUT_SELFTEST_CASES,
            *LAYOUT_IMPORT_SELFTEST_CASES, *LAYOUT_RULES_SELFTEST_CASES,
            *QUANTUM_NOISE_SELFTEST_CASES, *RESONANCE_WINDOW_SELFTEST_CASES, *APP_SELFTEST_CASES,
            *RCWA_SELFTEST_CASES, *PLANE_WAVE_SELFTEST_CASES, *PICKLABLE_ERROR_SELFTEST_CASES)


def register(registry):
    """Register the built-in StudyTypes 'time_dependent', 'stationary', 'frequency_domain', 'mode_analysis',
    'eigenfrequency' (study_eigenfrequency), 'optimization' (study_optimization), 'thermal_noise'
    (study_thermal_noise), 'nonlinear_frequency_domain' (study_nonlinear), 'optomechanics' (study_optomechanics),
    'quantum_noise' (study_quantum_noise) and 'frequency_response' (study_frequency_response), then the model-layer
    selftest loader."""
    registry.register_study(StudyType(
        TIME_DEPENDENT_STUDY, 'Time dependent',
        summary='Steps every physics forward in time and stores field snapshots along the way, and the derived values '
                'at every output time. Needs at least one physics that changes in time, such as time-domain light or '
                'transient heat.',
        description='Advances every physics in ticks of dt_sync, the smallest dt_limit of the physics (EM: its '
                    'Courant step); a physics with every = n steps on every n-th tick over n * dt_sync. Couplings '
                    'apply after every tick at their own every and are flushed at the end of the run, also on '
                    'cancel. Derived values: every one without a source at every output time (summary.json '
                    'derived_series), not only at the end; over_time of a derived value gives its largest or smallest '
                    'value over every step. stages: parts of the run with their own time step and output interval.',
        params=_TIME_DEPENDENT_PARAMS, requires_time_stepping=True, run=_run_time_dependent,
        validate=_with_parity_sectors(lambda vctx, values: [*stage_issues(vctx, values), *corner_issues(vctx, values)]),
        time_counts=_time_dependent_counts,
        final_state_settings={'output_interval': 0.0, 'n_snapshots': 1}))
    registry.register_study(StudyType(
        STATIONARY_STUDY, 'Stationary',
        summary='Solves the steady state of every physics, repeating coupled physics until they agree. Time-domain '
                'wave physics cannot use it.',
        description='Steady solve of every physics at t = 0; coupled physics repeat until the primary fields reach '
                    'a fixed point (tolerance) or max_iterations. FDFD and em_eme types solve at their wavelength '
                    'setting; with heat every iteration re-solves them at the latest temperature and hands their '
                    'absorbed power to heat. EM FDTD: use time_dependent; em_modes: mode_analysis.',
        params=_STATIONARY_PARAMS, run=_run_stationary, validate=_with_parity_sectors(), supports_adaptation=True,
        time_counts=_fixed_point_counts))
    registry.register_study(StudyType(
        FREQUENCY_DOMAIN_STUDY, 'Frequency domain',
        summary='Solves the frequency-domain wave physics at a list of wavelengths. Heat or current physics are first '
                'solved to a steady state shared by every wavelength; when the absorbed light heats the model back, '
                'each wavelength is solved together with the heat, continuing from the previous one.',
        description='Time-harmonic solves (exp(+j omega t), omega = 2 pi c / wavelength) of every harmonic physics '
                    'once per wavelength, in list order; the study wavelengths override the wavelength setting '
                    '(em_modes: n_modes modes per wavelength, its mode_number mode in the snapshot, mode_dispersion '
                    'results versus wavelength; em_fdfd_conical at a fixed k_z; em_fdfd_3d on a tetrahedra mesh only: '
                    'volume sources and port excitations on one factor per wavelength, S matrix in its s_parameters '
                    'table). Time-domain types (em_fdtd_*: '
                    'harmonic FDTD) instead run one pulse after the background solve with a running DFT of the whole '
                    'window at every wavelength until the field energy falls below auto_shutoff of its peak (or '
                    'max_duration), divided by the spectrum of their shared source waveform (every source of one such '
                    'physics: the same gaussian or ricker waveform, wavelength and bandwidth): the phasor response to '
                    'a unit source at phase 0, as FDFD gives it (fields <component>_re / _im / _abs / _phase, '
                    'e_abs_harmonic, e_intensity_harmonic, absorbed_power_harmonic; ez / hz: the out-of-plane '
                    'component, stored by default ez_abs / hz_abs; em_fdtd_3d: ex, ey, ez at the cell centres, stored '
                    'by default e_abs_harmonic; em_fdtd_bor: see its type); their monitors keep their own '
                    'unnormalised pulse spectra. Memory: 8 (ez) / 24 (hz, 3D) B per window cell and wavelength. '
                    'Background physics iterate to a stationary fixed point (max_iterations, tolerance), then every '
                    'coupling into the harmonic physics (and material properties of background fields such as T) '
                    'applies once, so every wavelength sees the same background. Coupled wavelength scan (an enabled '
                    'coupling or material property reads a harmonic physics, e.g. em_heat_joule from FDFD; every '
                    'physics must then support stationary: no em_modes or time-domain type): each wavelength is a '
                    'stationary fixed point of every physics (max_iterations, tolerance, relaxation), warm-started '
                    'from the previous one in list order: ascending scans blue to red (the thermal triangle of a '
                    'red-shifting ring), descending red to blue (hysteresis); a wavelength that does not converge '
                    'warns and the scan continues; summary fixed_point over all wavelengths (converged = all, '
                    'iterations and relative_change the largest) and wavelength_fixed_points [{wavelength, converged, '
                    'iterations, relative_change, tolerance}]; a cancel inside a wavelength leaves its monitors at the '
                    'last iterate. Default stored fields include <field>_re / _im (|field|^2 per wavelength). The last '
                    'wavelength stays the live state; feature results hold every wavelength (sorted by wavelength; '
                    'snapshot labels keep the solve order).',
        params=_FREQUENCY_DOMAIN_PARAMS, background_study=STATIONARY_STUDY, run=_run_frequency_domain,
        validate=_with_parity_sectors(_validate_frequency_domain), coupled_points=True, supports_adaptation=True,
        supports_solved_physics=True,
        feedback_alternative='use a stationary study for one wavelength, a parameter sweep over the wavelength for '
                             'several', time_counts=_frequency_domain_counts,
        solver_protocols=(HarmonicSolver, PulsedHarmonicSolver)))
    registry.register_study(StudyType(
        MODE_ANALYSIS_STUDY, 'Mode analysis',
        summary='Computes the guided modes of a waveguide cross-section at one wavelength. Any heat or current physics '
                'is first solved to a steady state, so the modes see, for example, a heated waveguide.',
        description='Every mode physics (em_modes) computes n_modes modes at its wavelength setting (xy = the '
                    'cross-section, propagation along z). Background physics iterate to a stationary fixed point '
                    '(max_iterations, tolerance), then every coupling into the mode physics (and material properties '
                    'of background fields such as T) applies once; couplings or material properties reading a mode '
                    'physics: validation error. Snapshots per mode number k in the em_modes rank order (descending '
                    'Re(beta^2)); n_eff complex when lossy; several em_modes physics: names and values joined; mirror '
                    'faces add the parity ("mode k [x_lo symmetric]: ..."). Afterwards each em_modes physics shows its '
                    'mode_number mode; ticks = the mode snapshots. n_eff versus a parameter: a sweep with a derived '
                    'value of mode_table; versus wavelength: frequency_domain.',
        params=_MODE_ANALYSIS_PARAMS, background_study=STATIONARY_STUDY, run=_run_mode_analysis,
        validate=_with_parity_sectors(), supports_adaptation=True, supports_solved_physics=True,
        time_counts=_fixed_point_counts, solver_protocols=(ModeSolver,)))
    from . import (study_buckling, study_eigenfrequency, study_frequency_response, study_nonlinear, study_optimization,
                   study_optomechanics, study_quantum_noise, study_thermal_noise)   # they import this module's helpers
    from . import study_load_path, study_nonlinear_vibration, study_periodic, study_port_sweep, study_pull_in
    # in this order: the registry's study type order
    for module in (study_eigenfrequency, study_optimization, study_thermal_noise, study_nonlinear, study_optomechanics,
                   study_quantum_noise, study_frequency_response, study_buckling, study_periodic, study_port_sweep,
                   study_pull_in, study_load_path, study_nonlinear_vibration):
        module.register(registry)
    registry.register_selftests(_selftest_cases)


# ---- helpers ----
class _SnapshotRecorder:
    """Appends Snapshots of the stored fields to session.snapshots (Session.stored_field: native window cells up to
    SNAPSHOT_PIXELS cells, graded or not, else the cell under each pixel centre, plus the display image where it
    differs; 3D: the mid-height z cut plus each StudySpec.stored_cuts plane in
    Snapshot.cuts, and the profile of the line curves of _segment_curves in Snapshot.segments); intermediate ones
    stop above 1 GB. With a series_axis ('time' | 'wavelength') every record also
    evaluates the source-free derived values on the live state (derived_series). With session.keep_solutions each
    snapshot also keeps per physics the solution its fields render from (Snapshot.solutions, _solutions)."""

    def __init__(self, session, emit, series_axis=None):
        self._session = session
        self._emit = emit
        self.series_axis = series_axis
        self.fixed_physics = frozenset()   # unchanged after their solve until the study ends (_background_stage)
        # physics whose material arrays may change during the study (couplings / dynamic updates write them;
        # optimization: every physics): their stored solutions also hold the materials
        targets = [_coupling_targets(coupling) for coupling in session.runner.couplings]
        self.changing_materials = (frozenset(session.runner.physics) if any(not names for names in targets)
                                   else frozenset().union(*targets))
        self._keep_solutions = session.keep_solutions
        available = host_memory.available_bytes() if self._keep_solutions else None
        self._solution_budget = (_SOLUTION_FALLBACK_BYTES if available is None
                                 else int(_SOLUTION_HOST_FRACTION * available))
        self._solution_bytes = sum(solution.nbytes for snapshot in session.snapshots
                                   for solution in snapshot.solutions.values() if isinstance(solution, StoredSolution))
        self._counted_arrays = set()   # ids of host arrays already counted (states may share one by reference)
        self._solutions_full = False
        self._series_x = []
        self._series = {}   # source-free derived values whose referenced derived values are in the series too
        for derived in session.spec.derived_values:
            if derived.source is None and earlier_derived_names(session.spec, derived) <= set(self._series):
                self._series[derived.name] = []
        self._series_failed = set()   # derived value names whose evaluation failed (warned once)
        self._start_tick = session.runner.tick
        self._cuts = stored_cut_planes(session)
        available = {(physics, info.name) for physics, info in session.available_fields()}
        self._fields = []   # (key, physics, component, native per cut: [default cut, *stored cuts])
        for key in _stored_field_keys(session):
            physics, _, component = key.partition('.')
            if (physics, component) not in available:
                raise ValueError(f"stored field '{key}' is not an output field of this model; available: "
                                 f"{sorted(f'{name}.{field_name}' for name, field_name in available)}")
            # native window cells of the physics' own mesh up to SNAPSHOT_PIXELS per cut (3D: the mid-height z cut;
            # a triangle mesh: its elements, always a raster)
            window_shape = session.window_shape(physics)
            native = [math.prod(window_shape[:2]) <= SNAPSHOT_PIXELS]
            for axis, _ in self._cuts:
                in_plane = [count for name, count in zip('xyz', window_shape) if name != axis]
                native.append(in_plane[0] * in_plane[1] <= SNAPSHOT_PIXELS)
            self._fields.append((key, physics, component, native))
        self._segments = _segment_curves(session, available, emit)
        self._unread_lines = set()   # names of _segments that _segment could not read
        self._told_too_fine = False
        self._last_reads = {}   # (key, cut index) | ('segment', name) -> the last FieldData / LineProfile read
        self._stored_bytes = snapshot_bytes(session.snapshots)
        self.full = False

    @run_times.timed(run_times.OUTPUT_STEP, 'snapshots')
    def record(self, final=False, label=None, blank_physics=(), wavelength=None, selections=None):
        """Store the current state, labelled e.g. 'lambda = 1550 nm' (skipped once full unless final); the fields of
        blank_physics are NaN (they hold a solution other than the label's, e.g. fewer modes). The derived series
        takes a point at session.time or `wavelength` [m] (series_axis) even when full. final: the state the session
        keeps after the study; selections {physics: (select(solver, key), key)}: the solutions the solvers keep
        themselves (modes, resonances, harmonic frequencies, channels)."""
        session = self._session
        if self.series_axis is not None:
            # a final record is never the start: a value missing in every point is told there
            self._record_series(session.time if self.series_axis == 'time' else wavelength,
                                at_start=(self.series_axis == 'time' and not final
                                          and session.runner.tick == self._start_tick))
        if self.full and not final:
            return
        planes = [None] + list(self._cuts)
        stored = [{} for _ in planes]   # per cut: 0 the default cut, then the stored cuts
        computed_segments, pending = {}, list(self._segments)
        for key, physics, component, native in self._fields:
            with session.shared_plane_reads():   # 3D without device_plane: every cut of this field from one volume
                for cut_index, plane in enumerate(planes):
                    stored[cut_index][key] = self._field_data(key, physics, component, native, plane, cut_index,
                                                              blank_physics)
                for segment in [segment for segment in pending if segment[1:3] == (physics, component)]:
                    computed_segments[segment[0]] = self._segment(segment, blank_physics)
                    pending.remove(segment)
        for segment in pending:
            computed_segments[segment[0]] = self._segment(segment, blank_physics)
        fields, cuts = stored[0], stored[1:]
        segments = {name: computed_segments[name] for name in [segment[0] for segment in self._segments]
                    if computed_segments[name] is not None}
        session.snapshots.append(Snapshot(time=float(session.time), fields=fields, label=label, cuts=cuts,
                                          segments=segments,
                                          solutions=self._solutions(final, blank_physics, selections or {})))
        self._stored_bytes += snapshot_bytes(session.snapshots[-1:])
        if not (final or self.full) and self._stored_bytes > SNAPSHOT_BYTE_LIMIT:
            self.full = True
            self._emit(LogEvent('warning', f'stored snapshots exceed {SNAPSHOT_BYTE_LIMIT / 2**30:.0f} GB; '
                                           f'only the final state will be stored'))

    def _solutions(self, final, blank_physics, selections):
        """Snapshot.solutions of one record ({} unless keep_solutions): per non-blank physics its selection, else
        LIVE_SOLUTION (final record or fixed physics), else a StoredSolution of a SolutionStateSolver while the kept
        host copies fit _solution_budget (one warning when they stop); a physics without any renders stored fields
        only."""
        if not self._keep_solutions:
            return {}
        solutions = {}
        for name, solver in self._session.runner.physics.items():
            if name in blank_physics:
                continue
            if name in selections:
                select, key = selections[name]
                solutions[name] = SelectedSolution(select, key)
            elif final or name in self.fixed_physics:
                solutions[name] = LIVE_SOLUTION
            elif isinstance(solver, SolutionStateSolver) and not self._solutions_full:
                materials = name in self.changing_materials
                state = solver.solution_state(materials=materials)
                # nbytes = what this snapshot adds (arrays shared with earlier states are held once; kept alive by
                # those states, so their ids stay unique)
                stored = StoredSolution(state, materials, solution_bytes(state, self._counted_arrays))
                if self._solution_bytes + stored.nbytes > self._solution_budget:
                    self._solutions_full = True
                    self._emit(LogEvent('info', f'snapshot solutions reached '
                                                f'{gpu_memory.format_bytes(self._solution_budget)} of host memory (a '
                                                'quarter of the free RAM): later snapshots show their stored fields '
                                                'only; the final state renders any field'))
                    continue
                self._solution_bytes += stored.nbytes
                solutions[name] = stored
        return solutions

    def derived_series(self):
        """'xy' dict (plain lists) of the source-free derived values at every recorded point (x = time [s] or
        wavelength [m] in record order), None below 2 points or without such derived values."""
        if len(self._series_x) < 2 or not self._series:
            return None
        time_axis = self.series_axis == 'time'
        return {'kind': 'xy', 'x': list(self._series_x), 'x_label': 'Time' if time_axis else 'Wavelength',
                'x_unit': 's' if time_axis else 'm', 'y_label': 'Derived value',
                'series': {name: list(values) for name, values in self._series.items()},
                'series_units': {name: '' for name in self._series}}

    def _record_series(self, x, at_start=False):
        """One derived-series point at x: each source-free derived value of the live state (NaN + one warning per
        name when it fails; a GPU OOM raises). at_start (time axis, before the first step): NaN without a warning for a
        value that needs a scalar output no solver reports yet, itself or through an earlier derived value."""
        if x is None or not self._series:
            return
        session = self._session
        self._series_x.append(float(x))
        point_values = {}   # this point's values, for derived values referencing earlier ones
        unreported = set()   # at_start: names without a value yet
        with session.shared_field_reads():   # each window field read once per point
            for derived in session.spec.derived_values:
                if derived.name not in self._series:
                    continue
                waits = bool(unreported and earlier_derived_names(session.spec, derived) & unreported)
                try:
                    value = float(session.derived_value(derived, earlier=point_values))
                except Exception as exc:   # text only: user input, as Session.derived_values
                    if gpu_memory.is_out_of_memory(exc):
                        raise
                    value = math.nan
                    waits = (waits or isinstance(exc, LevelNotReached)
                             or (at_start and isinstance(exc, ScalarNotReported)))
                    if not waits and derived.name not in self._series_failed:
                        self._series_failed.add(derived.name)
                        self._emit(LogEvent('warning', f"derived value '{derived.name}' along the study: "
                                                       f'{_failure_message(exc)} (NaN; further points not reported)'))
                if waits:
                    unreported.add(derived.name)
                point_values[derived.name] = value
                self._series[derived.name].append(value)

    def _field_data(self, key, physics, component, native, plane, cut_index, blank_physics):
        """FieldData of a stored field in one cut (None = the default cut; cut_index 0, the stored cuts 1, 2, ...); a
        blank physics' field is NaN, copied from its last stored FieldData without a read when there is one."""
        last = self._last_reads.get((key, cut_index))
        if physics in blank_physics and last is not None:
            return blank_field(last)
        read = partial(self._session.stored_field, component, physics=physics, plane=plane,
                       max_pixels=SNAPSHOT_PIXELS, cells=native[cut_index])
        try:
            field_data = read()
        except CutTooFine as exc:   # a picture is no reason to lose the solution: the lattice cut is stored
            samples, self._session.cut_samples = self._session.cut_samples, None
            try:
                field_data = read()
            finally:
                self._session.cut_samples = samples
            if not self._told_too_fine:
                self._told_too_fine = True
                self._emit(LogEvent('warning', f'study cut_samples {samples}: {exc}; cut planes are stored without '
                                               'their finer pictures'))
        if physics in blank_physics:
            field_data = blank_field(field_data)
        self._last_reads[(key, cut_index)] = field_data
        return field_data

    def _segment(self, segment, blank_physics):
        """LineProfile of one line curve (_segment_curves entry); NaN for a blank physics (as _field_data); None for an
        interface whose side cannot be read on this line (one warning: a curve must not cost the run)."""
        name, physics, component, start, end, sampling, side = segment
        last = self._last_reads.get(('segment', name))
        if physics in blank_physics and last is not None:
            return replace(last, values=np.full_like(last.values, np.nan))
        if name in self._unread_lines:
            return None
        try:
            profile = (self._session.cut_line_profile(component, start, end, physics=physics, side=side)
                       if len(start) == 2 else
                       self._session.segment_profile(component, start, end, physics=physics, sampling=sampling))
        except ValueError as exc:
            if not side[0]:
                raise
            self._unread_lines.add(name)
            self._emit(LogEvent('warning', f"line curve '{name}': not recorded in the snapshots ({exc})"))
            return None
        if physics in blank_physics:
            profile = replace(profile, values=np.full_like(profile.values, np.nan))
        self._last_reads[('segment', name)] = profile
        return profile


def _segment_curves(session, available, emit):
    """[(curve name, physics, component, start, end, sampling, (interface, projection))] of the line curves a snapshot
    records (Snapshot.segments): every 3D segment and, for fields on element meshes, every line (on tetrahedra as the
    segment at the height of its z cut), since the stored field holds samples of the solution only. A curve whose field
    this study does not offer or whose line does not evaluate is skipped with a warning."""
    segments = []
    for curve in session.spec.analytic_curves:
        physics, _, component = curve.field.partition('.')
        segment = is_segment_3d(curve.line)
        if curve.target != 'line' or not (segment or field_on_elements(session.spec, physics)):
            continue
        try:
            start, end = line_endpoints(curve.line, session.parameters)
            if not segment and session.domain.dimensions == 3:
                height = cut_plane(line_plane(curve, session.parameters), session.domain.size_z)[1]
                start, end = (*start, height), (*end, height)
        except ValueError as exc:
            emit(LogEvent('warning', f"line curve '{curve.name}': not recorded in the snapshots ({exc})"))
            continue
        if (physics, component) not in available:
            emit(LogEvent('warning', f"line curve '{curve.name}': field '{curve.field}' is not available in this "
                                     'study, so the snapshots hold no profile of it'))
            continue
        segments.append((curve.name, physics, component, start, end, curve.sampling,
                         (curve.interface, curve.projection)))
    return segments


def stored_cut_planes(session):
    """[(axis, position [m])] of StudySpec.stored_cuts (the Session.field planes snapshots add) and, unless they have
    it, the cut through a window one cell thick (layer_axis); ValueError on a bad entry (validate reports it first)."""
    planes, parameters = [], session.parameters
    for cut in session.spec.study.stored_cuts:
        if not (isinstance(cut, (list, tuple)) and len(cut) == 2 and cut[0] in ('x', 'y', 'z')):
            raise ValueError(f"stored cut must be ['x' | 'y' | 'z', position in m], got {cut!r}")
        planes.append((cut[0], evaluate_scalar(cut[1], parameters)))
    layer = layer_axis(session.window_shape())
    centres = session.cut_centers(layer) if layer is not None else ()   # none in a cylindrical sector: z cuts only
    if centres and all(axis != layer for axis, _ in planes):
        planes.append((layer, float(centres[0])))
    return planes


class _LiveFeed:
    """Rate-limited LiveFrames (control.live_field, default the first physics' primary field) and LiveResults
    (none when control.live_results is False)."""

    def __init__(self, session, control, emit, frame_rate_hz):
        self._session = session
        self._control = control
        self._emit = emit
        self._frame_period = 1.0 / frame_rate_hz if frame_rate_hz > 0.0 else None   # None = no frames
        self._last_frame = -math.inf
        self._last_results = -math.inf
        self._default_field = next(iter(_primary_fields(session)), None)   # first physics' primary field
        self._timeseries = _result_features(session, ('timeseries',)) if control.live_results else []
        self._rejected_request = None

    @run_times.timed(run_times.OUTPUT_STEP, 'live view')
    def update(self, final=False):
        """Emit what is due (everything when final)."""
        now = time.perf_counter()
        if self._frame_period is not None and (final or now - self._last_frame >= self._frame_period):
            self._last_frame = now
            frame = self._frame()
            if frame is not None:
                self._emit(LiveFrame(frame))
        if self._timeseries and (final or now - self._last_results >= _LIVE_RESULT_PERIOD):
            self._last_results = now
            self._emit(LiveResults({key: _decimated(self._session.feature_result(*key))
                                    for key in self._timeseries}))

    def _frame(self):
        """FieldData of the requested live field, else the default one; a failing field is reported once (a
        renderer error must not end the study; a GPU OOM still raises); None without a field."""
        request = self._control.live_field
        if request is not None:
            physics, component, max_pixels = request
            try:
                return self._session.display_field(component, physics=physics, max_pixels=max_pixels)
            except Exception as exc:   # text only
                if gpu_memory.is_out_of_memory(exc):
                    raise
                if request != self._rejected_request:   # report each bad request once
                    self._rejected_request = request
                    self._emit(LogEvent('warning', f'live field {physics}.{component} is not available '
                                                   f'({_failure_message(exc)}); showing the default field'))
        if self._default_field is None:
            return None
        physics, component = self._default_field
        try:
            return self._session.display_field(component, physics=physics, max_pixels=_LIVE_PIXELS)
        except Exception as exc:   # text only: no live frames for the rest of the run
            if gpu_memory.is_out_of_memory(exc):
                raise
            self._default_field = None
            self._emit(LogEvent('warning', f'live field {physics}.{component} failed ({_failure_message(exc)}); no '
                                           'live view for the rest of this run'))
            return None


def _log_solve_summaries(physics, emit, suffix):
    """Info line '<name>: <solve_summary()><suffix>' per solver with a solve_summary (FDFD: back end, unknowns, times,
    factor size), so the log names the linear solver and the cost of one solve."""
    for name, solver in physics.items():
        summary = solver.solve_summary() if hasattr(solver, 'solve_summary') else None
        if summary:
            emit(LogEvent('info', f'{name}: {summary}{suffix}'))


def _duration_text(seconds):
    """'12.3 s', '3.52 min' or '4.27 h' of a wall time [s]."""
    if seconds < 120.0:
        return f'{seconds:.3g} s'
    if seconds < 7200.0:
        return f'{seconds / 60.0:.3g} min'
    return f'{seconds / 3600.0:.3g} h'


class _StageProgress:
    """The run's stages (names in order, equal shares of the run fraction): stage_emit(name) re-emits each Progress of
    that stage with its fraction / wall time as stage_fraction / stage_elapsed and the run's as fraction / wall_elapsed;
    other events pass through."""

    def __init__(self, emit, names):
        self._emit = emit
        self.names = tuple(names)
        self._wall_start = run_clock()

    def stage_emit(self, name):
        index = self.names.index(name)

        def emit(event):
            if isinstance(event, Progress):
                stage_fraction = _clamped_fraction(event)
                event = replace(event, fraction=(index + stage_fraction) / len(self.names),
                                wall_elapsed=run_clock() - self._wall_start, stages=self.names,
                                stage_index=index, stage_fraction=stage_fraction, stage_elapsed=event.wall_elapsed,
                                counted=event.counted if index == len(self.names) - 1 else ())   # else not all
            self._emit(event)
        return emit


def _physics_text(session, name):
    """'name (type label)' of a built physics for progress messages."""
    for physics_spec in session.spec.physics:
        if physics_spec.name == name:
            return f'{name} ({session.registry.physics_type(physics_spec.type).label})'
    return name


def _read_sources(physics):
    """read_sources() of every SourceReadingSolver of {name: solver} (solver_hooks), once all of them have solved."""
    for name, solver in physics.items():
        if isinstance(solver, SourceReadingSolver):
            with run_times.work(name, 'read the sources'):
                solver.read_sources()


def run_convergence(summary) -> tuple:
    """(True / False, None without an iterative solve that records it; [what did not converge]) of a study summary:
    its fixed point and its nonlinear optics solves (not a power sweep, which tells it per point)."""
    fixed_point, unconverged = summary.get('fixed_point'), []
    solves = {name: record for name, record in (summary.get('nonlinear_solve') or {}).items()
              if record['mode'] != 'undepleted' and 'power_sweep' not in record}
    if fixed_point is not None and not fixed_point['converged']:
        unconverged.append(f"fixed point did not converge in {fixed_point['iterations']} iterations (relative change "
                           f"{fixed_point['relative_change']:.2e} > tolerance {fixed_point['tolerance']:.2e})")
    for name, record in solves.items():
        if not record['converged']:
            unconverged.append(f"nonlinear solve of '{name}' did not converge (residual {record['residual']:.2e} > "
                               f"tolerance {record['tolerance']:.2e}): {record['stop_reason']}")
    return (None if fixed_point is None and not solves else not unconverged), unconverged


class _SolverWarnings:
    """Logs the first unconverged solve of each physics in a run (solvers with n_unconverged / last_warning) and the
    entries a solver appends to its runtime_warnings list during the run."""

    def __init__(self, physics, emit):
        self._emit = emit
        self._baseline = {name: (solver, self._unconverged(solver)) for name, solver in physics.items()
                          if hasattr(solver, 'n_unconverged')}
        self._runtime_logged = {name: (solver, len(solver.runtime_warnings)) for name, solver in physics.items()
                                if hasattr(solver, 'runtime_warnings')}

    @staticmethod
    def _unconverged(solver) -> int:
        return solver.n_unconverged - getattr(solver, 'n_unconverged_taken_back', 0)

    def check(self):
        for name, (solver, count_before) in list(self._baseline.items()):
            if self._unconverged(solver) > count_before:
                del self._baseline[name]
                self._emit(LogEvent('warning', f"{solver.last_warning}; further unconverged solves of '{name}' "
                                               f"in this run are not reported"))
        for name, (solver, n_logged) in list(self._runtime_logged.items()):
            for message in solver.runtime_warnings[n_logged:]:
                self._emit(LogEvent('warning', f"physics '{name}': {message}"))
            self._runtime_logged[name] = (solver, len(solver.runtime_warnings))


class _WarningLog:
    """emit callback of one run_study: passes every event on and remembers the messages, so that what the computed
    results of its sessions have to say is told once (tell_result_warnings). A line that several builds of the run say
    in the same words (a sweep value, a run of a parameter study) is passed on once. A StudyFailed gets the record of
    times (core.run_times.RunTimes), wherever it comes from. What later values or builds repeat with other numbers waits
    for tell_repeated (repeated_warnings)."""

    def __init__(self, emit, times=None):
        self._emit = emit
        self._times = times
        self._messages = {}       # message -> level, but for those of tell()
        self._build_lines = set()    # (level, message) of the builds
        self._told_once = set()      # keys of first()
        self._repeated, self._held_back = RepeatedWarnings(), set()
        self._told = {}           # lines of tell() -> level: equal texts of two results are two lines

    def __call__(self, event):
        if isinstance(event, LogEvent) and event.of_build:
            line = event.level, event.message
            if line in self._build_lines:
                return
            self._build_lines.add(line)
        if isinstance(event, SweepStep):
            self.next_run()
        if isinstance(event, LogEvent) and event.level == 'warning' and self._repeated.holds_back(event.message):
            self._held_back.add(event.message)
            return
        if isinstance(event, LogEvent) and self._messages.get(event.message) != 'warning':
            self._messages[event.message] = event.level
        if self._times is not None and isinstance(event, StudyFailed):
            event.run_times = self._times.record()
        self._emit(event)

    def next_run(self) -> None:
        """A new sweep value or build: what it says again with other numbers is held back."""
        self._repeated.next_run()

    def tell_repeated(self) -> None:
        """One warning in place of each that several values or builds said with other numbers, with their ranges."""
        for text, replaced in self._repeated.merged():
            for message in replaced:
                self._messages.pop(message, None)
                self._held_back.add(message)
            self._messages[text] = 'warning'
            self._emit(LogEvent('warning', text, replaces=replaced))

    def first(self, key, *others) -> bool:
        """Whether to emit the line `key` now (at once): True the first time in the run, and not after one of `others`
        (growing_modes: no info after a warning)."""
        first = self._told_once.isdisjoint((key, *others))
        self._told_once.add(key)
        return first

    @property
    def warnings(self) -> list:
        return [text for lines in (self._messages, self._told) for text, level in lines.items() if level == 'warning']

    def _holds(self, level, text) -> bool:
        """True when a message holds the text already (level 'warning': a warning)."""
        return any(text in message for message, told in self._messages.items() if level != 'warning' or told == level)

    def tell_solver(self, name, text) -> None:
        """A runtime warning of a physics, unless the study has logged it."""
        line = f"physics '{name}': {text}"
        if line not in self._messages and line not in self._held_back and not self._holds('warning', text):
            self(LogEvent('warning', line))

    def tell(self, level, source, text) -> None:
        """A text of the result `source`, unless a message holds it."""
        line = f'{source}: {text}'
        if line not in self._told and not self._holds(level, text):
            self._told[line] = level
            self._emit(LogEvent(level, line))


def _tell_solver_warnings(session) -> None:
    """The runtime_warnings and runtime_notes of the solvers, and what the host libraries they used have to say, that
    the log of the study does not hold yet."""
    if session.warning_log is None:
        return
    for level, text in library_notes():
        session.warning_log.tell(level, 'Solvers', text)
    for name, solver in session.physics.items():
        for message in list(getattr(solver, 'runtime_warnings', ())):
            session.warning_log.tell_solver(name, message)
        for note in getattr(solver, 'runtime_notes', ()):              # of the state shown now, never a warning
            session.warning_log.tell('info', f"physics '{name}'", note)


def tell_result_warnings(session, results) -> None:
    """Into the run log, each text once per run_study: the runtime_warnings of the solvers that the study has not
    logged (added while results were computed) and their runtime_notes, then
    'physics.feature: text' of the 'warnings' (what may make a result wrong) and, as info, the 'notes' of
    {'physics.feature': result dict}. Nothing after a build or during a run, whose results are not final."""
    log = session.warning_log
    if log is None or not session.run_finished:
        return
    _tell_solver_warnings(session)
    for key, result in results.items():
        for level, entry in (('warning', 'warnings'), ('info', 'notes')):
            for text in result.get(entry) or ():
                log.tell(level, key, text)
    if fitted := [result['Q_s'] for result in results.values() if 'Q_s' in result]:   # Butterworth-Van Dyke fits
        _tell_driven_rounding(session, fitted, log)


class _FixedPointMonitor:
    """Relative change of the primary fields of the named physics between stationary iterations; heat T is monitored
    as its rise T_rise (float32 T near 300 K quantises at ~3e-5 K, a floor above the tolerance for small rises)."""

    def __init__(self, session, physics_names):
        self._fields = []
        for name, component in _primary_fields(session):
            if name not in physics_names:
                continue
            renderer = session.renderer(name)
            if component == 'T' and 'T_rise' in renderer.field_infos:
                component = 'T_rise'
            self._fields.append((renderer, component, renderer.device_field(component).copy()))

    @run_times.timed(run_times.COUPLINGS_STEP, 'change of the fields')
    def relative_change(self):
        """max over fields of max|f_new - f_old| / max(max|f_new|, 1e-30) (fused reductions: no window-sized
        temporaries; NaN propagates); keeps f_new as f_old."""
        ratios = []
        for renderer, component, previous in self._fields:
            current = renderer.device_field(component)
            xp = array_module_of(current)
            if xp is np:   # cpu backend: numpy reductions (np.max keeps a NaN like the fused kernels)
                scale = np.maximum(np.max(np.abs(current)), _CONVERGENCE_FLOOR)
                ratios.append(np.max(np.abs(current - previous)) / scale)
            else:
                scale = cp.maximum(axis_first_reduce(_max_abs, current, combine=_peak), _CONVERGENCE_FLOOR)
                ratios.append(axis_first_reduce(_max_abs_difference, current, previous, combine=_peak) / scale)
            xp.copyto(previous, current)
        return float(array_module_of(ratios[0]).stack(ratios).max())


def _primary_fields(session):
    """[(physics, component)] of each physics' primary output field (its first one when none is marked primary)."""
    primaries = []
    for physics in session.physics:
        primary = primary_field_info(session.renderer(physics).field_infos.values())
        if primary is not None:
            primaries.append((physics, primary.name))
    return primaries


def _coupling_sources(coupling):
    """frozenset of the physics names a runner coupling reads (its source_fields)."""
    return frozenset(physics for physics, _ in coupling.source_fields)


def _coupling_targets(coupling):
    """frozenset of the physics names a runner coupling writes (a CouplingGroup: its terms' targets); empty for a
    DynamicMaterialUpdate, which writes the shared MaterialGrid."""
    targets = {term.target for term in getattr(coupling, 'terms', ())}
    target = getattr(coupling, 'target', None)
    if target is not None:
        targets.add(target)
    return frozenset(targets)


def _coupling_physics(coupling):
    """Physics names a runner coupling reads or writes: source_fields plus its targets."""
    return _coupling_sources(coupling) | _coupling_targets(coupling)


def _writes_only_sinks(coupling, loop_members):
    """True for a coupling with named targets outside the fixed-point loop (a DynamicMaterialUpdate writes every
    physics, so it never is)."""
    targets = _coupling_targets(coupling)
    return bool(targets) and not targets & loop_members


def _stationary_roles(physics_names, couplings):
    """(loop, sinks) for solve_stationary: a sink feeds no coupling writing a remaining physics (a DynamicMaterialUpdate
    writes all of them) and is solved once after the fixed point; loop in runner order, sinks upstream first."""
    loop = list(physics_names)
    removed = []   # downstream first
    while True:
        members = frozenset(loop)
        sink = next((name for name in loop if not _feeds_members(name, couplings, members)), None)
        if sink is None:
            return loop, removed[::-1]
        loop.remove(sink)
        removed.append(sink)


def _feeds_members(name, couplings, members):
    """True when a coupling reading physics `name` writes one of members (a DynamicMaterialUpdate: any of them)."""
    return any(name in _coupling_sources(coupling) and (_coupling_targets(coupling) or members) & members
               for coupling in couplings)


def _coupling_schedule(order, couplings):
    """Gauss-Seidel apply lists: [0] = couplings reading no physics of `order` (applied before the first step), [i] =
    couplings whose last source in `order` is order[i - 1] (applied right after its step); runner order kept."""
    position = {name: index for index, name in enumerate(order, start=1)}
    schedule = [[] for _ in range(len(order) + 1)]
    for coupling in couplings:
        last_source = max((position[name] for name in _coupling_sources(coupling) if name in position), default=0)
        schedule[last_source].append(coupling)
    return schedule


def _gauss_seidel_sweep(runner, order, schedule, before_step=None):
    """step(0.0, inf) of each physics in order (before_step(name) first), each coupling apply_now'd as soon as all its
    sources in order stepped."""
    for coupling in schedule[0]:
        with coupling_span(coupling):
            coupling.apply_now(runner.physics)   # every solver: a material update notifies all of them
    for index, name in enumerate(order, start=1):
        if before_step is not None:
            before_step(name)
        with run_times.work(name):
            runner.physics[name].step(0.0, math.inf)
        runner.solved.add(name)
        for coupling in schedule[index]:
            with coupling_span(coupling):
                coupling.apply_now(runner.physics)


def _is_loop_back(coupling, index, position):
    """True for a coupling applied after step `index` that writes a physics already stepped in the sweep (a
    DynamicMaterialUpdate writes all); position = {physics: 1-based sweep index}."""
    target_positions = [position[name] for name in _coupling_targets(coupling) if name in position]
    return not target_positions or min(target_positions) <= index


def _has_loop_back(schedule, order):
    """True when a loop schedule holds a loop-back coupling (its first sweep solves with slot values from before it)."""
    position = {name: index for index, name in enumerate(order, start=1)}
    return any(_is_loop_back(coupling, index, position)
               for index, couplings in enumerate(schedule[1:], start=1) for coupling in couplings)


def _wrap_loop_back(schedule, order, wrap):
    """Copy of a loop schedule with each loop-back coupling replaced by wrap(coupling) (_RelaxedTransfer,
    _MixedTransfer): the iterate the next sweep starts from."""
    position = {name: index for index, name in enumerate(order, start=1)}
    wrapped = [list(schedule[0])]   # reads no loop physics: constant input, nothing to relax
    for index, couplings in enumerate(schedule[1:], start=1):
        wrapped.append([wrap(coupling) if _is_loop_back(coupling, index, position) else coupling
                        for coupling in couplings])
    return wrapped


# largest relative difference between the material value a converged sweep was solved with and the one its fields ask
# for (at least 10 tolerances): a converged loop has ~ tolerance x the sensitivity of the value, a false one ~1
_MISMATCH_LIMIT = 0.1


class _Mismatch(NamedTuple):
    """A material value far from what the state asks for: its name, the largest magnitudes applied and asked for, the
    largest difference over the larger of them."""
    name: str
    applied: float
    asked: float
    relative: float


def _worst_mismatch(schedule, mixer, physics_by_name, tolerance):
    """_Mismatch of the relaxed / mixed loop-back material value (parts with judged_at_convergence) that differs most
    from the one the solved fields ask for, None when all are within max(_MISMATCH_LIMIT, 10 tolerance). Such a value
    can be wrong by decades while the primary fields no longer move (a layer made far too conductive carries no
    voltage: V does not depend on it), which their relative change cannot show. Source slots act linearly on the
    fields, so the change shows them; without relaxation or mixing the asked value itself is injected. Costs one
    evaluation of the values, at a sweep within tolerance only."""
    worst = None
    for coupling in (coupling for couplings in schedule for coupling in couplings):
        if not isinstance(coupling, (_RelaxedTransfer, _MixedTransfer)):
            continue
        for part, asked, applied, scale in coupling.compared_values(physics_by_name):
            xp = array_module_of(asked)
            difference, size_applied, size_asked = xp.abs(asked - applied), xp.abs(applied), xp.abs(asked)
            mask = getattr(part, 'mask', None)
            if mask is not None:
                mask = xp.broadcast_to(to_host(mask) if xp is np else xp.asarray(mask), difference.shape)
                difference, size_applied, size_asked = (xp.where(mask, values, 0.0) for values in (
                    difference, size_applied, size_asked))
            largest, size_applied, size_asked = (float(xp.max(values)) for values in (
                difference, size_applied, size_asked))
            size = max(size_applied, size_asked)
            relative = scale * largest / size if size > 0.0 else 0.0
            if not math.isfinite(relative):
                relative = math.inf
            if worst is None or relative > worst.relative:
                worst = _Mismatch(getattr(part, 'name', '') or type(part).__name__, size_applied, size_asked, relative)
    return worst if worst is not None and worst.relative > max(_MISMATCH_LIMIT, 10.0 * tolerance) else None


def _relax_in_place_host(value, relaxation, previous):
    previous += relaxation * (value - previous)
    return previous


# previous += relaxation * (value - previous) in one pass (relaxation cast to T; value and previous of one dtype,
# else cupy raises): a _RelaxedTransfer keeps one copy per part and no per-sweep temporaries
_relax_in_place = twin('model.relax_in_place', cp.ElementwiseKernel(
    'T value, T relaxation', 'T previous', 'previous = previous + relaxation * (value - previous)',
    'open_sol_relax_in_place'), _relax_in_place_host)


class _RelaxedTransfer:
    """Stationary loop-back coupling injecting previous + relaxation * (new - previous) per term (CouplingTerm,
    CouplingGroup terms, DynamicMaterialUpdate); the first transfer goes in unrelaxed (as a copy). The relaxed value
    is the kept array itself, updated in place right before its write (a slot keeping it by reference sees each
    relaxed value, as with a fresh array)."""

    def __init__(self, coupling, relaxation):
        self._parts = getattr(coupling, 'terms', (coupling,))
        self._relaxation = relaxation
        self._previous = {}   # part -> last injected value (own copy: transfer values may be live state arrays)

    def apply_now(self, physics_by_name):
        for part in self._parts:
            value = part.transfer_value(physics_by_name)
            if value is None:
                continue
            previous = self._previous.get(part)
            if previous is None:
                self._previous[part] = value = value.copy() if hasattr(value, 'copy') else value
            elif isinstance(previous, (np.ndarray, cp.ndarray)):   # in place: no relaxation temporaries
                _relax_in_place(value, previous.dtype.type(self._relaxation), previous)
                value = previous
            else:
                self._previous[part] = value = previous + self._relaxation * (value - previous)
            part.write(physics_by_name, value)

    def compared_values(self, physics_by_name):
        """Yield (part, value asked for by the present fields, injected value, factor) of the material values: the last
        sweep was solved with the value before the injection, factor = 1 / |1 - relaxation| times as far off."""
        for part, previous in self._previous.items():
            if getattr(part, 'judged_at_convergence', False):
                value = part.transfer_value(physics_by_name)
                xp = array_module_of(previous)
                yield part, xp.asarray(value), xp.asarray(previous), 1.0 / abs(1.0 - self._relaxation)


class _MixedTransfer:
    """Stationary loop-back coupling under Anderson mixing: injects each part's new value at once (physics later in
    the sweep see it, as plain Gauss-Seidel) and records it for the _LoopBackMixer's re-injection before the next
    sweep."""

    def __init__(self, coupling, mixer):
        self._parts = getattr(coupling, 'terms', (coupling,))
        self._mixer = mixer

    def apply_now(self, physics_by_name):
        for part in self._parts:
            value = part.transfer_value(physics_by_name)
            if value is None:
                continue
            self._mixer.record(part, value)
            part.write(physics_by_name, value)

    def compared_values(self, physics_by_name):
        """_RelaxedTransfer.compared_values: the new value of the last sweep against the mixed one it started from."""
        for part in self._parts:
            if getattr(part, 'judged_at_convergence', False):
                pair = self._mixer.compared(part)
                if pair is not None:
                    yield (part, *pair, 1.0)


class _LoopBackMixer:
    """Anderson acceleration of a stationary loop (core.damped_iteration.AndersonHistory, depth m, mixing parameter =
    relaxation) on host float64 copies of every loop-back part, each scaled by its largest magnitude: mix() before
    sweep 2 takes the injected values as the first iterate, before sweep 3 re-injects a relaxed step, from sweep 4
    the mixed one. Complex values are mixed as real pairs (real coefficients); a change of the recorded parts restarts
    the history."""

    def __init__(self, depth, relaxation):
        self._depth = int(depth)
        self._relaxation = float(relaxation)
        self._history = None
        self._layout = None   # ((part, size), ...) of the stacked vector the history holds
        self._current = {}    # part -> host float64 iterate the running sweep started from
        self._pending = {}    # part -> (host float64 new value, (shape, dtype, array module) of the transfer value)

    def record(self, part, value):
        """Keep a part's new value of this sweep (host float64 copy) for the next mix."""
        array = np.array(to_host(value), copy=True)
        flat = (np.ascontiguousarray(array, dtype=np.complex128).ravel().view(np.float64)
                if np.iscomplexobj(array) else array.astype(np.float64).ravel())
        module = array_module_of(value) if hasattr(value, 'shape') else None
        self._pending[part] = (flat, (array.shape, array.dtype, module))

    def compared(self, part):
        """(new value of the last sweep, value that sweep was solved with) of a part, host float64 in the value's shape;
        None before both exist."""
        if part not in self._pending or part not in self._current:
            return None
        flat, (shape, dtype, _) = self._pending[part]
        if flat.size != self._current[part].size or np.issubdtype(dtype, np.complexfloating):
            return None
        return flat.reshape(shape), self._current[part].reshape(shape)

    def mix(self, physics_by_name):
        """Re-inject every part recorded in the last sweep with the mixed iterate the next sweep starts from."""
        pending, self._pending = self._pending, {}
        if not pending:
            return
        layout = tuple((part, flat.size) for part, (flat, _) in pending.items())
        if layout != self._layout:   # first sweep or other parts: the injected values start a new history
            self._history = AndersonHistory(self._depth)
            self._layout = layout
            self._current = {part: flat for part, (flat, _) in pending.items()}
            return
        state = np.concatenate([self._current[part] for part, _ in layout])
        new = np.concatenate([pending[part][0] for part, _ in layout])
        scale = np.concatenate([np.full(size, max(float(np.max(np.abs(pending[part][0]), initial=0.0)),
                                                  float(np.max(np.abs(self._current[part]), initial=0.0)),
                                                  _CONVERGENCE_FLOOR))
                                for part, size in layout])
        mixed = state + self._history.step(state, new - state, scale, self._relaxation)
        offset = 0
        for part, size in layout:
            flat = mixed[offset:offset + size]
            offset += size
            self._current[part] = flat
            part.write(physics_by_name, _restored_value(flat, *pending[part][1]))


def _restored_value(flat, shape, dtype, module):
    """A transfer value of the recorded shape, dtype and array module (None: a Python scalar) from host float64."""
    values = flat[0::2] + 1j * flat[1::2] if np.issubdtype(dtype, np.complexfloating) else flat
    if module is None:
        return values.astype(dtype).reshape(shape).item()
    return module.asarray(values.astype(dtype).reshape(shape))


def _stored_field_keys(session):
    """'physics.component' keys stored in snapshots: StudySpec.stored_fields, or ([], the industry-standard 'all') every
    available output field: first each physics' primary (frequency_domain: a renderer's harmonic_primary) and its
    '<base>_im' partner, then the StudyType's default_stored_fields (e.g. optimization: design_density), then the
    rest except the on_request ones (FieldInfo: derived at every read, stored only when named)."""
    requested = list(session.spec.study.stored_fields)
    if requested:
        return requested
    frequency_domain = session.spec.study.type == FREQUENCY_DOMAIN_STUDY
    keys = []
    for physics, component in _primary_fields(session):
        harmonic_primary = getattr(session.renderer(physics), 'harmonic_primary', '') if frequency_domain else ''
        component = harmonic_primary or component
        keys.append(f'{physics}.{component}')
        imaginary_component = component[:-len('_re')] + '_im' if component.endswith('_re') else None
        if imaginary_component in session.renderer(physics).field_infos:
            keys.append(f'{physics}.{imaginary_component}')
    default_stored_fields = session.registry.study_type(session.spec.study.type).default_stored_fields
    if default_stored_fields is not None:
        keys += [key for key in default_stored_fields(session.spec) if key not in keys]
    available_keys = [f'{physics}.{info.name}' for physics, info in session.available_fields() if not info.on_request]
    keys += [key for key in available_keys if key not in keys]
    return keys


def _result_features(session, result_kinds):
    """[(physics, feature)] of built features whose FeatureType.result_kind is in result_kinds (spec order)."""
    registry = session.registry
    found = []
    for physics_spec in session.spec.physics:
        physics_type = registry.physics_type(physics_spec.type)
        for feature_spec in physics_spec.features:
            key = (physics_spec.name, feature_spec.name)
            if key in session.features and physics_type.feature_type(feature_spec.type).result_kind in result_kinds:
                found.append(key)
    return found


def _decimated(result):
    """Timeseries result with at most 4000 samples: the min and max sample of each bin in time order (keeps the
    envelope, no stride aliasing), 'decimation_stride' = samples per bin; too sparse for an FFT."""
    times = np.asarray(result['t'])
    values = np.asarray(result['values'])
    n_samples = times.size
    if n_samples <= _LIVE_RESULT_POINTS:
        return result
    bin_size = -(-n_samples // (_LIVE_RESULT_POINTS // 2))
    n_bins = -(-n_samples // bin_size)
    padded = np.full(n_bins * bin_size, values[-1], dtype=values.dtype)   # last bin padded with its last sample
    padded[:n_samples] = values
    bins = padded.reshape(n_bins, bin_size)
    bin_starts = np.arange(n_bins) * bin_size
    min_index = np.minimum(bin_starts + np.argmin(bins, axis=1), n_samples - 1)
    max_index = np.minimum(bin_starts + np.argmax(bins, axis=1), n_samples - 1)
    picked = np.sort(np.stack([min_index, max_index], axis=1), axis=1).ravel()
    return {**result, 't': times[picked], 'values': values[picked], 'decimation_stride': int(bin_size)}


def _next_chunk_ticks(chunk_ticks, ticks_done, seconds):
    """Ticks for the next chunk aiming at ~0.1 s wall time, growing at most 4x per chunk."""
    if ticks_done == 0 or seconds <= 0.0:
        return chunk_ticks
    return max(1, min(4 * chunk_ticks, int(ticks_done * _CHUNK_SECONDS / seconds)))


class _PulseClock:
    """Chunks and end of one pulse. The field energy is tested at ticks that follow from dt, the source's end and the
    energies of the earlier tests alone, never at the chunk ends, whose ticks follow the wall time (_next_chunk_ticks):
    two runs of a model, on a slow or a fast machine, end at the same tick. Tests, at whole blocks of
    _PULSE_TICK_BLOCK ticks: _PULSE_SOURCE_TESTS over the second half of the source, the last at its end, then after a
    share of the elapsed ticks (_PULSE_TEST_SHARES: smaller, the nearer the energy is to the level). decayed: the
    source has ended and the energy is <= auto_shutoff x the largest one tested."""

    def __init__(self, source_end, max_duration, dt, auto_shutoff):
        self.source_ticks = max(1, math.ceil(source_end / dt))
        self.last_tick = max(1, math.ceil(max_duration / dt * (1.0 - 1e-9)))
        self.auto_shutoff = auto_shutoff
        self.ticks = 0             # done
        self.stop = None           # 'decayed' | 'max_duration'
        self.peak_energy = 0.0
        self.energy_ratio = None   # of the latest test (None: none yet)
        self._next_test = min(self._whole_blocks(self.source_ticks / 2), self.last_tick)
        self._chunk_ticks = 1

    @staticmethod
    def _whole_blocks(ticks) -> int:
        return math.ceil(ticks / _PULSE_TICK_BLOCK) * _PULSE_TICK_BLOCK

    def next_chunk(self) -> int:
        """Ticks of the next chunk: ~0.1 s of wall time, rounded to a whole share of the ticks up to the next test."""
        left = self._next_test - self.ticks
        chunk = math.ceil(left / max(1, round(left / self._chunk_ticks)))
        return chunk if chunk < _PULSE_TICK_BLOCK else min(self._whole_blocks(chunk), left)

    def advanced(self, ticks) -> bool:
        """Book a chunk that ran; True when the energy is due now (tested)."""
        self.ticks += ticks
        if self.ticks > self._next_test:
            raise RuntimeError(f'pulse: tick {self.ticks} is past the energy test at tick {self._next_test}')
        return self.ticks == self._next_test

    def tested(self, energy) -> None:
        """The energy at a due tick: ratio, stop and the next test."""
        self.peak_energy = max(self.peak_energy, energy)
        self.energy_ratio = ratio = energy / self.peak_energy if self.peak_energy > 0.0 else 0.0
        if self.ticks >= self.source_ticks and ratio <= self.auto_shutoff:
            self.stop = 'decayed'
        elif self.ticks >= self.last_tick:
            self.stop = 'max_duration'
        elif self.ticks < self.source_ticks:
            spacing = max(self.source_ticks / (2 * (_PULSE_SOURCE_TESTS - 1)), 2 * _PULSE_TICK_BLOCK)
            self._next_test = min(self._whole_blocks(min(self.ticks + spacing, self.source_ticks)), self.last_tick)
        else:
            share = next(share for above, share in _PULSE_TEST_SHARES if ratio > above * self.auto_shutoff)
            spacing = max(share * self.ticks, 2 * _PULSE_TICK_BLOCK)
            self._next_test = min(self._whole_blocks(self.ticks + spacing), self.last_tick)

    def timed(self, ticks, seconds) -> None:
        """The wall time of the chunk that ran, for the length of the next one."""
        self._chunk_ticks = _next_chunk_ticks(self._chunk_ticks, ticks, seconds)

    @property
    def text(self) -> str:
        """'field energy 1.2e-03 of its peak' of the latest test, for the progress line."""
        return ('the source is on' if self.energy_ratio is None
                else f'field energy {self.energy_ratio:.1e} of its peak')


def _next_output_time(t_now, t_start, output_interval, dt_sync):
    """First output time t_start + k * interval beyond t_now + dt/2, at least one tick ahead (float safety)."""
    k = math.floor((t_now + 0.5 * dt_sync - t_start) / output_interval) + 1
    return max(t_start + k * output_interval, t_now + dt_sync)


def _time_progress(runner, t_start, t_final, tick_start, wall_start, message='', total_ticks=None):
    """Progress of a time-dependent run (rate = mean ticks per wall second since the start); total_ticks: the fraction
    counts ticks (stages with steps of different length), not time."""
    wall = run_clock() - wall_start
    span = t_final - t_start
    fraction = min(max((runner.t - t_start) / span, 0.0), 1.0) if span > 0.0 else 1.0
    ticks = runner.tick - tick_start
    if total_ticks:
        fraction = min(ticks / total_ticks, 1.0)
    return Progress(fraction, runner.t, t_final, runner.tick, wall, ticks / wall if wall > 0.0 else 0.0, message)


def _count_progress(runner, fraction, ticks, wall_start, message, tick_unit, counted=()):
    """Progress of a stage counting solves (iterations, wavelengths, mode / eigen solves, factorisations): ticks done
    at their mean rate since wall_start, at the runner's current t."""
    wall = run_clock() - wall_start
    return Progress(fraction, runner.t, runner.t, ticks, wall, ticks / wall if wall > 0.0 else 0.0, message,
                    tick_unit=tick_unit, counted=counted)


def _fixed_point_fraction(iteration, max_iterations, first_change, relative_change, tolerance):
    """Fixed-point progress: 1 once converged, else the larger of iterations / max_iterations and the share of the
    decades from the first relative change down to the tolerance already covered (at most 0.99)."""
    if relative_change <= tolerance:
        return 1.0
    fraction = iteration / max_iterations
    if math.isfinite(first_change) and first_change > tolerance and 0.0 < relative_change < first_change:
        decades = math.log(first_change / relative_change) / math.log(first_change / tolerance)
        fraction = max(fraction, min(decades, 0.99))
    return min(fraction, 1.0)


def _log_to(emit, of_build=False):
    """log(level, message) callback (BuildContext.log) that emits LogEvents."""
    def log(level, message):
        emit(LogEvent(level, message, of_build))
    return log


def _failure_message(exc):
    """str(exc) for model errors (they carry issues), else 'TypeName: message'."""
    if getattr(exc, 'issues', None) is not None:
        return str(exc)
    return f'{type(exc).__name__}: {exc}'


def _record_failure(exc):
    """_RunFailure (message, traceback text, out_of_memory; build_memory None) of the exception being handled; a GPU OOM
    message names the budget and the remedies. Call inside `except` and keep only this text (the traceback holds the
    run's GPU arrays)."""
    out_of_memory = gpu_memory.is_out_of_memory(exc)
    message = gpu_memory.out_of_memory_message(exc) if out_of_memory else _failure_message(exc)
    return _RunFailure(message, traceback.format_exc(), out_of_memory, memory_shortage=shortage_of(exc))


def _shortage_record(shortage):
    """The JSON record of a MemoryShortage in a run table, None without one."""
    return None if shortage is None else shortage.record()
