"""Run status texts of the GUI (web.server -> `run_status` event): the toolbar progress line and bar, the Progress tab
rows (`PROGRESS_FIELDS`) and build-memory table, the memory gauge text and tooltip, and the log lines of build / study
ends. `RunStatus` is the state of one window's last Build / Compute request; its handlers take the worker's events
(attribute access: Progress, SweepStep, BuildSummary, MemoryStatus, DeviceInfo) and return the log lines the front end
writes to Messages. Plain text only."""
import math
import numbers
import time

from ..core.gpu_memory import estimate_range_text, format_bytes
from ..model.result_views import rate_text
from .form_text import NO_VALUE, format_quantity
from .results_text import format_duration, study_summary_text

MEMORY_WARNING_FRACTION = 0.9    # the gauge turns red above this fraction of the budget
PROGRESS_FIELDS = (('status', 'Status'), ('stage', 'Current stage'), ('stages', 'Stages'),
                   ('time', 'Simulated time'), ('tick', 'Step / iteration / wavelength'),
                   ('speed', 'Speed'), ('elapsed', 'Elapsed time'), ('eta', 'Time remaining'), ('sweep', 'Sweep'),
                   ('build', 'Last build'), ('gpu', 'Graphics card memory'))
MEMORY_LEGEND = ('In use: simulation data of this program. Reserved: memory it keeps for reuse.\n\n'
                 'Limit: the most it may reserve, set before each job. Other: graphics driver, libraries and other '
                 'programs.\n\nAvailable processor memory: free main memory (RAM), the limit of the processor-side '
                 'solvers.')
BUILD_MEMORY_TIP = ('Graphics card memory each step of the last build added. "Build temporaries freed" is the '
                    'memory the build needed only while it ran (masks, coordinate grids), returned at its end.\n\n'
                    'The peak is the most the build held at once. The estimate is computed before building; a '
                    'large difference is reported as a warning.')
BUILD_MEMORY_HEADERS = ('Build stage', 'Graphics card memory')
PROGRESS_BAR_TIP = ('Progress of the whole run: every stage (background solve, wavelength solves, ...) and every '
                    'sweep value.\n\nThe Progress tab shows the current stage on its own.')
MEMORY_STARTING = 'GPU: starting up…'
QUIT_WAIT_TEXT = ('Waiting for the running solve…\nThe current calculation (on the graphics card or the processor) has '
                  'to finish before open_sol can exit cleanly.\nForce quit ends the process now; unsaved changes are '
                  'lost.')


def finite(value) -> bool:
    """True for a finite real number (numpy scalars included, bools excluded)."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


def unit_interval(value) -> float:
    return min(1.0, max(0.0, float(value))) if finite(value) else 0.0


def eta_text(fraction, elapsed) -> str:
    """Remaining wall time extrapolated linearly from the completed fraction."""
    if not finite(elapsed) or fraction <= 0.0:
        return NO_VALUE
    return format_duration(elapsed * (1.0 - fraction) / fraction)


def stages_text(stages, stage_index, stage_fraction) -> str:
    """'Background solve ✓ → Wavelength solves (45 %) → ...': done, current and waiting stages of a run."""
    parts = []
    for position, name in enumerate(stages):
        if position < stage_index:
            parts.append(f'{name} ✓')
        elif position == stage_index:
            parts.append(f'{name} ({100.0 * stage_fraction:.0f} %)')
        else:
            parts.append(name)
    return ' → '.join(parts)


def build_memory_rows(record) -> list:
    """(stage, size text) rows of the build-memory table from a build ledger record (Session.build_memory layout);
    [] for None."""
    if not record:
        return []
    failed_owner = record.get('failed_owner')
    rows = [(f'{owner} (ran out / failed here)' if owner == failed_owner else owner, format_bytes(size))
            for owner, size in record.get('breakdown') or ()]
    rows.append(('Kept by the model' if failed_owner is None else 'Held at the failure',
                 format_bytes(record.get('total_bytes'))))
    rows.append(('Build peak', format_bytes(record.get('peak_bytes'))))
    rows.append(('Limit', format_bytes(record.get('budget'))))
    estimate = record.get('estimate')
    if estimate:
        for label, key, deviation_key in (('Estimate: kept', 'gpu_steady', 'steady_deviation'),
                                          ('Estimate: build peak', 'gpu_build_peak', 'peak_deviation')):
            deviation = estimate.get(deviation_key)
            deviation_text = '' if deviation is None else f' (measured {deviation:+.0%})'
            rows.append((label, estimate_range_text(estimate, key) + deviation_text))
        if estimate.get('host'):
            rows.append(('Estimate: processor memory', format_bytes(estimate.get('host'))))
    return rows


def summary_build_record(summary):
    """The build ledger record of a BuildSummary (None without a measured peak)."""
    if summary.gpu_peak_bytes is None:
        return None
    return {'breakdown': summary.gpu_breakdown, 'total_bytes': sum(size for _, size in summary.gpu_breakdown),
            'peak_bytes': summary.gpu_peak_bytes, 'budget': summary.gpu_budget, 'failed_owner': None,
            'estimate': summary.gpu_estimate}


def built_progress_text(summary) -> str:
    """Last build row / log text: cells, dx, dt, GPU memory, build peak and time of a BuildSummary."""
    z_count = f' × {summary.nz}' if summary.nz > 1 else ''
    parts = [f'{summary.nx} × {summary.ny}{z_count} cells ({int(summary.n_cells):,})']
    if summary.dx_min == summary.dx_max:
        parts.append(f'dx {format_quantity(summary.dx_min, "m")}')
    else:
        parts.append(f'dx {format_quantity(summary.dx_min, "m")} - {format_quantity(summary.dx_max, "m")}')
    if summary.dt is not None:
        parts.append(f'dt {format_quantity(summary.dt, "s")}')
    session_gpu_bytes = summary.session_gpu_bytes   # this build's share of the pool, None without a baseline
    parts.append(f'GPU {format_bytes(summary.gpu_bytes if session_gpu_bytes is None else session_gpu_bytes)}')
    if summary.gpu_peak_bytes is not None:
        parts.append(f'build peak {format_bytes(summary.gpu_peak_bytes)}')
    parts.append(f'built in {summary.build_seconds:.2f} s')
    return ', '.join(parts)


def device_text(device) -> str:
    """Memory tooltip header from the worker's start-up DeviceInfo (kind 'cpu': no usable graphics card)."""
    if getattr(device, 'kind', 'gpu') == 'cpu':
        return (f'{device.name}: no usable graphics card, models run on the processor; '
                f'{format_bytes(device.total_bytes)} memory, {format_bytes(device.free_bytes)} available at start-up')
    return (f'{device.name} (graphics card {device.device_id}): {format_bytes(device.total_bytes)} total, '
            f'{format_bytes(device.free_bytes)} free at start-up')


def memory_gauge(status) -> dict:
    """{fraction, percent, text, warning} of the status-bar gauge for a MemoryStatus: the pool used against the
    budget (the device total before one is set); on the processor the host RAM in use (all programs) against the
    installed RAM."""
    on_cpu = getattr(status, 'kind', 'gpu') == 'cpu'
    used = status.device_total - status.device_free if on_cpu else status.pool_used
    limit = status.device_total if on_cpu or not status.budget else status.budget
    fraction = used / limit if finite(used) and finite(limit) and limit > 0 else 0.0
    if on_cpu:
        text = f'CPU memory {format_bytes(used)} / {format_bytes(limit)} (available {format_bytes(status.device_free)})'
    else:
        text = (f'GPU {format_bytes(status.pool_used)} / {format_bytes(limit)} '
                f'(card {format_bytes(status.device_total)}; other {format_bytes(status.other)})')
    return {'fraction': unit_interval(fraction), 'percent': f'{100 * fraction:.0f}%', 'text': text,
            'warning': fraction > MEMORY_WARNING_FRACTION}


def memory_tooltip_lines(header, status) -> list:
    """Gauge tooltip lines: the device header, then the counters of `status` (None before the first MemoryStatus);
    the legend (MEMORY_LEGEND) goes below them once a status exists."""
    lines = [header] if header else []
    if status is not None and getattr(status, 'kind', 'gpu') == 'cpu':
        lines += [f'In use by all programs: {format_bytes(status.device_total - status.device_free)}',
                  f'Available: {format_bytes(status.device_free)} of {format_bytes(status.device_total)}']
    elif status is not None:
        budget_text = 'not set' if status.budget is None else format_bytes(status.budget)
        lines += [f'In use: {format_bytes(status.pool_used)}',
                  f'Reserved: {format_bytes(status.pool_reserved)}',
                  f'Free on the card: {format_bytes(status.device_free)} of {format_bytes(status.device_total)}',
                  f'Limit: {budget_text}',
                  f'Other: {format_bytes(status.other)}']
        if status.host_available is not None:
            lines.append(f'Available processor memory: {format_bytes(status.host_available)}')
    return lines


def derived_values_text(summary) -> str:
    """'Derived values: a = 1.2 (reference ..., relative error ...), ...' of a study summary ('' without any)."""
    def listed(heading, derived, references, errors):
        return heading + ', '.join(
            f'{name} = {value:.6g}' + ('' if name not in references else ' (reference not available)'
                                       if math.isnan(references[name]) else
                                       f' (reference {references[name]:.6g}, relative error {errors[name]:.6g})')
            for name, value in derived.items()) if derived else ''
    across = summary.get('across_sweep') or {}
    return '. '.join(filter(None, (
        listed('Derived values: ', summary.get('derived') or {}, summary.get('derived_reference') or {},
               summary.get('derived_error') or {}),
        listed(f"Across the sweep of {across.get('parameter')}: ", across.get('derived') or {},
               across.get('reference') or {}, across.get('error') or {}))))


class RunStatus:
    """The progress texts of one window. After each call `snapshot()` holds what the front end shows:
    `label` (toolbar text, its tooltip `label_tip`), `overall` / `stage_fraction` (0..1 bars), `bar_text` ('45%' or
    'Stage i/n: 45%'), `fields` (PROGRESS_FIELDS key -> text), `build_memory` (rows), `memory` (memory_gauge dict or
    None) and the memory tooltip. Handlers returning a list give the (level, text) lines to log, in order."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self.job_kind = None              # 'build' | 'run' of the last request
        self.run_started_at = None
        self._paused_total = 0.0          # clock seconds paused in this job (taken off the sweep's elapsed time)
        self._paused_at = None
        self.sweep_position = None        # (index, count) of the running sweep step
        self.sweep_text = ''
        self.build_failed_in_job = False
        self.device_header = ''
        self.memory = None
        self.memory_status = None
        self.fields = {key: NO_VALUE for key, _label in PROGRESS_FIELDS}
        self.build_memory = []
        self.overall = 0.0
        self.stage_fraction = 0.0
        self.bar_stage = ''
        self.label = self.label_tip = ''
        # what the solve flow marks as running (app_state.flow_story.running_boxes): 'build' / 'study' / '' and the
        # study's progress stage name ('' : none named)
        self.phase = ''
        self.stage_name = ''
        self.set_text('Idle')

    # ---- requests ----
    def start_job(self, job_kind, label):
        self.job_kind = job_kind
        self.run_started_at = self._clock()
        self._paused_total, self._paused_at = 0.0, None
        self.build_failed_in_job = False
        self.sweep_position = None
        self.sweep_text = ''
        self.reset(label)
        self.phase, self.stage_name = 'build', ''

    def reset(self, label):
        """Empty bars and blank rows (the device memory row is kept); label becomes the status text."""
        self.overall = self.stage_fraction = 0.0
        self.bar_stage = ''
        for key in self.fields:
            if key != 'gpu':                  # kept until the next MemoryStatus
                self.fields[key] = NO_VALUE
        self.build_memory = []
        self.set_text(label)

    def set_text(self, text):
        self.label = self.label_tip = text
        self.fields['status'] = text

    def paused_changed(self, paused, busy):
        if paused and self._paused_at is None:
            self._paused_at = self._clock()
        elif not paused and self._paused_at is not None:
            self._paused_total += self._clock() - self._paused_at
            self._paused_at = None
        if paused:
            self.set_text('Paused')
        elif busy:
            self.set_text('Running')

    def _running_seconds(self):
        """Clock seconds since start_job without the paused ones (None before a job): the elapsed time of the sweep's
        time remaining, as model.study.run_clock is the one of Progress.wall_elapsed."""
        if self.run_started_at is None:
            return None
        now = self._clock()
        paused = self._paused_total + (now - self._paused_at if self._paused_at is not None else 0.0)
        return now - self.run_started_at - paused

    # ---- worker events ----
    def progress(self, progress, paused):
        """Bar = the whole run (stages and sweep values); the text names the stage and what is solved now. Time
        remaining: whole sweep, else the current stage of a run with several (later stages are unknown)."""
        fraction = unit_interval(progress.fraction)
        stages = tuple(progress.stages or ())
        stage_index = progress.stage_index if 0 <= progress.stage_index < len(stages) else None
        stage_name = stages[stage_index] if stage_index is not None else ''
        self.stage_name = stage_name
        # model.study's build progress (a sweep value's build too; a refinement level's or an estimation evaluation's
        # build keeps Progress.building under the outer stage name)
        if stage_name == 'Building' or getattr(progress, 'building', False):
            self.phase = 'build'
        elif stage_name and self.phase == 'build':   # a study stage after a sweep value's build
            self.phase = 'study'
        stage_fraction = fraction if progress.stage_fraction is None else unit_interval(progress.stage_fraction)
        stage_elapsed = progress.wall_elapsed if progress.stage_elapsed is None else progress.stage_elapsed
        several_stages = len(stages) > 1 and stage_index is not None   # 'Stage i/n' texts need a valid index
        if self.sweep_position is not None and not progress.at_once:   # at_once: it is the whole sweep's already
            index, count = self.sweep_position
            overall = unit_interval((index + fraction) / max(count, 1))
            elapsed = self._running_seconds()
            eta = eta_text(overall, elapsed)
            eta_line = f'Time remaining {eta}'
        elif several_stages:
            overall = fraction
            eta = eta_text(stage_fraction, stage_elapsed)
            eta_line = f'{eta} left in this stage'
        else:
            overall = fraction
            eta = eta_text(fraction, progress.wall_elapsed)
            eta_line = f'Time remaining {eta}'
        message = 'Paused' if paused else (progress.message or stage_name or 'Running')
        stage_line = f'Stage {stage_index + 1}/{len(stages)} {stage_name}' if several_stages else stage_name
        self.overall = overall
        self.stage_fraction = stage_fraction
        self.bar_stage = f'Stage {stage_index + 1}/{len(stages)}: ' if several_stages else ''
        headline = f'{stage_line}: {message}' if stage_line and message != stage_name else message
        label_parts = [headline, eta_line] + ([self.sweep_text] if self.sweep_text else [])
        self.label = ' | '.join(label_parts)
        self.label_tip = '\n'.join(label_parts)
        fields = self.fields
        fields['status'] = message
        fields['stage'] = (f'{stage_line}, {format_duration(stage_elapsed)} so far, '
                           f'{eta_text(stage_fraction, stage_elapsed)} left' if stage_line else NO_VALUE)
        fields['stages'] = NO_VALUE if stage_index is None else stages_text(stages, stage_index, stage_fraction)
        if finite(progress.t_end) and progress.t_end > 0:
            fields['time'] = f'{format_quantity(progress.t, "s")} / {format_quantity(progress.t_end, "s")}'
        else:
            fields['time'] = format_quantity(progress.t, 's')
        fields['tick'] = NO_VALUE if progress.tick is None else f'{progress.tick:,}'
        fields['speed'] = ((rate_text(progress.ticks_per_second, progress.tick_unit) or NO_VALUE)
                           if finite(progress.ticks_per_second) else NO_VALUE)
        fields['elapsed'] = format_duration(progress.wall_elapsed)
        fields['eta'] = f'{eta} (this stage)' if several_stages and self.sweep_position is None else eta

    def sweep_step(self, step) -> list:
        """SweepStep.index is 0-based; the bar and ETA then cover the whole sweep."""
        self.sweep_position = (int(step.index), int(step.count))
        value_text = f'{step.value:g}' if finite(step.value) else str(step.value)
        self.sweep_text = f'sweep {step.index + 1}/{step.count}: {step.parameter} = {value_text}'
        self.fields['sweep'] = self.sweep_text
        return [('info', self.sweep_text)]

    def study_started(self):
        self.phase, self.stage_name = 'study', ''
        self.set_text('Running')

    def study_finished(self, summary) -> tuple:
        """(status-bar text 'Study completed in 4.2 s', log lines)."""
        summary = summary or {}
        self.phase = self.stage_name = ''
        status = summary.get('status', 'completed')
        duration = format_duration(summary.get('wall_time'))
        self.bar_stage = ''
        if status == 'completed':
            self.overall = self.stage_fraction = 1.0
            text = f'Completed in {duration}'
        else:
            text = f'{str(status).capitalize()} after {duration}'
        self.sweep_position = None
        self.set_text(text)
        lines = [('info', study_summary_text(summary, duration))]
        derived = derived_values_text(summary)
        if derived:
            lines.append(('info', derived))
        return f'Study {text.lower()}', lines

    def study_failed(self, message, traceback_text) -> list:
        """Log lines of a failed study; [] when the job's single build failure was already reported (then the
        front end shows nothing more)."""
        in_sweep = self.sweep_position is not None
        self.phase = self.stage_name = ''
        self.sweep_position = None
        self.bar_stage = ''               # drop the 'Stage i/n' of the failed run
        if self.build_failed_in_job and not in_sweep:
            return []
        self.set_text('Failed')
        return [('error', f'Study failed: {message}')] + ([('info', traceback_text)] if traceback_text else [])

    def built(self, summary) -> list:
        self.build_failed_in_job = False     # a sweep value built after a failed one: later failures are new
        text = built_progress_text(summary)
        self.fields['build'] = text
        self.build_memory = build_memory_rows(summary_build_record(summary))
        if self.job_kind == 'build':
            self.overall = 1.0
            self.phase = self.stage_name = ''
            self.set_text('Built')
        return [('info', f'Built {summary.title!r}: {text}')]

    def build_failed(self, message, traceback_text, build_memory, with_issues) -> list:
        """Log lines of a failed build; the traceback only when no issues point at the nodes (the Validation tab
        shows those)."""
        self.build_failed_in_job = True
        self.phase = self.stage_name = ''
        self.set_text('Build failed')
        self.build_memory = build_memory_rows(build_memory)
        lines = [('error', f'Build failed: {message}')]
        if not with_issues and traceback_text:
            lines.append(('info', traceback_text))
        return lines

    def device(self, device):
        self.device_header = device_text(device)

    def memory_changed(self, status):
        self.memory_status = status
        self.memory = memory_gauge(status)
        self.fields['gpu'] = self.memory['text']

    @property
    def tooltip_lines(self) -> list:
        return memory_tooltip_lines(self.device_header, self.memory_status)

    @property
    def bar_text(self) -> str:
        """bar_stage and the whole percent, rounded down (to a tenth first: 0.29 * 100 is 28.999...)."""
        return f'{self.bar_stage}{int(round(1000 * self.overall)) // 10}%'

    def snapshot(self) -> dict:
        """JSON-ready state for the browser (web.server `run_status` event and /api/state)."""
        return {'label': self.label, 'label_tip': self.label_tip, 'overall': self.overall,
                'stage_fraction': self.stage_fraction, 'bar_text': self.bar_text,
                'fields': [[key, label, self.fields[key]] for key, label in PROGRESS_FIELDS],
                'build_memory': [list(row) for row in self.build_memory],
                'memory': self.memory, 'memory_tip': '\n'.join(self.tooltip_lines),
                'memory_legend': MEMORY_LEGEND if self.memory_status is not None else '',
                'flow_stage': {'phase': self.phase, 'stage': self.stage_name}}
