"""run (build + run a spec on the calling thread -> Results + run directory) and its pipeline: event collector, progress
printer, study execution, final status, post-run summary (digests, curve errors), figures and fallback report. The
GUI worker's save_session_run / export_session_html take the same post-run stage on a caller's live session."""
import contextlib
import math
import sys
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import __version__
from ..core import gpu_memory, host_memory
from ..core.backend import default_backend_name
from ..core.memory_shortage import MemoryShortage, NotEnoughMemoryError, shortage_of, worst_shortage
from ..core.picklable_error import PicklableError
from ..core.renderer import primary_field_info
from ..core.run_times import checked_level
from ..core.solver_base import ResultNotApplicable, ResultNotSolved
from ..io.results_io import (LOG_FILE, RUNNING_FILE, SUMMARY_FILE, field_digest, json_safe, result_digest,
                             write_json)
from ..io.run_status import RunStatus
from ..model.analytic import (built_parameters, curve_error, feature_curve_samples, line_cell_curve_values,
                              parameters_with, sweep_curve_values, sweep_simulated)
from ..model.builder import build as build_model
from ..model.conservation import conservation_messages, conservation_record
from ..model.derived_units import derived_units
from ..model.expressions import error_message
from ..model.meshing import backend_memory
from ..model.schema import Issue, get_registry, node_label, solver_backend, with_gui_run_features
from ..model.study import (LIVE_UPDATE_PARAM, BuildFailed, Built, LiveFrame, LiveResults, LogEvent, Progress,
                           RunControl, StudyFailed, StudyFinished, StudyStarted, SweepStep, cells_text,
                           checked_timing_runs, distinct_errors, field_meshes, not_solved_text, release_session,
                           run_convergence, run_study, tell_result_warnings)
from .common import (_apply_backend, _as_spec, _dft_intensity_stack, _dft_max_intensity, _error_text,
                     _host_field_record, _issue_record, _log_line, _model_file, apply_parameters)
from .field_pictures import beside_texts, picture_record, run_pictures, shown_cuts
from .results import _LIVE_RESULTS, Results
from .run_page import write_results_page

_LIVE_RESULTS_WARNING_PATTERN = r'\d+ earlier Results still hold a GPU session'   # start of _live_results_warning
# study summary keys copied into summary.json when the study set them (optimization, thermal_noise, mode_analysis,
# eigenfrequency / optomechanics, nonlinear_frequency_domain, frequency_response, a reduced frequency_domain sweep;
# convergence: StudySpec.adaptation,
# also written as convergence.json; estimation: StudySpec.estimation; quantum: quantum_noise, with noise_frequencies;
# resonance_window: a frequency window around a resonance; parameter_study: StudySpec.parameter_study, its
# runs also as parameter_study.csv)
_STUDY_SUMMARY_KEYS = ('optimization', 'noise_frequencies', 'n_modes', 'n_resonances', 'n_channels', 'nonlinear_solve',
                       'feedback', 'response_frequencies', 'frequency_sweep', 'convergence', 'estimation',
                       'wavelength_sweep', 'iteration_history', 'quantum', 'parameter_study', 'resonance_window')


class RunError(PicklableError, Exception):
    """A run that failed, from run(): message, traceback (text), warnings of the build and the run before it, errors
    (each different one once), results (the closed Results: summary(), log and what was computed; None when a study
    failed without out_dir). The text of the exception holds the errors and the warnings.
    Sent from a worker process it keeps all but results, which arrives as None: read the run directory instead."""

    not_sent = ('results',)

    def __init__(self, message, traceback_text, warnings=(), errors=(), results=None):
        further = [error for error in errors if error not in message and message not in error]
        super().__init__(message + ''.join(['\nErrors of the run:', *(f'\n- {error}' for error in further)]
                                           if further else []) + _warnings_text(warnings))
        self.message = message
        self.traceback = traceback_text
        self.warnings = list(warnings)
        self.errors = list(errors)
        self.results = results


class RunMemoryError(NotEnoughMemoryError, RunError):
    """RunError of a run that only too little free memory stopped (a refusal before the build or a failed allocation),
    so the model can be good and a later try can pass: where, needed_bytes, available_bytes, total_bytes."""

    def __init__(self, message, traceback_text, warnings=(), errors=(), results=None, shortage=None):
        RunError.__init__(self, message, traceback_text, warnings, errors, results)
        self.shortage = shortage


def _run_error(shortage, message, traceback_text, warnings, errors, results=None):
    """RunError, or RunMemoryError with the MemoryShortage `shortage`."""
    if shortage is None:
        return RunError(message, traceback_text, warnings, errors, results)
    return RunMemoryError(message, traceback_text, warnings, errors, results, shortage)


def _warnings_text(messages) -> str:
    """The warnings that came before a failure, for the text of its exception; '' without any."""
    return ''.join(['\nWarnings before it failed:', *(f'\n- {message}' for message in messages)]) if messages else ''


# ---- run ----
def run(spec, out_dir=None, max_wall_time=None, progress=None, figures=False, save_arrays=True,
        parameters=None, backend=None, snapshots=True, html=False, raise_on_failure=None, timing='basic',
        timing_runs=1, history=True) -> 'Results':
    """Build + run a spec on this thread, blocking (never next to a GUI BackendWorker in one process) -> Results; spec:
    a ModelSpec, a dict in the form of the model file, or the path of one; progress: False or None is silent, True
    prints short lines, those of the running study at most every 2 s (ProgressPrinter to stdout), or callable(event),
    which gets every event but live frames (str(event) is its short line; the lines of a long build come from a helper
    thread, one call at a time); parameters {name: expression} and backend ('auto' | 'gpu' | 'cpu':
    solver_defaults.backend) override the model (kept in model.json); snapshots False stores only the final state
    (StudyType.final_state_settings, not kept in model.json). html True
    (<out_dir>/<name>.html) or a path: writes the web page of the whole run (run_page), also of a failed one; an
    eigenfrequency run without a mode_shapes feature gets one (schema.with_gui_run_features, kept in model.json). With
    out_dir it always writes summary.json + log.txt (a failed report write: status 'failed'). timing is the level of
    summary 'run_times' (where the time went): 'basic', 'split' (waits for the graphics card at every timed part:
    slower, exact) or 'functions' (tables of Python functions per step: slower); the results are the same. timing_runs
    > 1 runs the model that often in a row for its times ('repeats': the first run includes imports and compiling);
    the results are those of the last run, max_wall_time holds for all together. history: a run of a model file (spec a
    path, or history the path of the file a ModelSpec came from) is added to the run history of this machine
    (times_report.history: first, previous, current run); False: not this one.

    A run that fails completely (invalid model, failed build, failed study: status 'failed') raises RunError, with
    out_dir after the report is written, with .errors and the closed .results. Every other run returns: look at
    Results.status before its values ('completed'; 'partial': values of a sweep failed; 'timeout', 'cancelled':
    stopped). raise_on_failure sets when it raises: None (default) for 'failed'; True for 'partial' too; False never for
    a study that failed: the Results come back with status 'failed', summary()['message'] and ['traceback'], and what
    was computed until then (a result that is not there says why when it is read), with and without out_dir. An invalid
    model or a failed build computes nothing: with out_dir False returns the report of it (status 'failed', 'issues'),
    without out_dir it raises its own exception whatever raise_on_failure is (ValueError, KeyError of an unknown
    parameter, ModelError, no GPU budget: RuntimeError). When only the memory
    free at that moment was too small, every one of them is a NotEnoughMemoryError as well (ModelMemoryError,
    RunMemoryError; open_sol.NotEnoughMemoryError) with where, needed_bytes, available_bytes and total_bytes, and the
    summary has them as 'memory_shortage': a script that runs designs side by side can try such a one again later."""
    if raise_on_failure not in (None, True, False):
        raise ValueError(f'raise_on_failure must be None, True or False, got {raise_on_failure!r}')
    if progress is True:
        progress = ProgressPrinter()
    elif progress is False:
        progress = None
    elif progress is not None and not callable(progress):
        raise TypeError(f'progress must be True, False, None or a function called with each event, got {progress!r}')
    timing, timing_runs = checked_level(timing), checked_timing_runs(timing_runs)
    max_wall_time = None if max_wall_time is None else float(max_wall_time)
    if max_wall_time is not None and not max_wall_time > 0.0:
        raise ValueError(f'max_wall_time must be > 0 s (or None), got {max_wall_time!r}')
    out_dir = None if out_dir is None else Path(out_dir)
    wall_start = time.perf_counter()
    collector = _Collector(progress, wall_start)
    live_warning = _live_results_warning()
    if live_warning is not None:
        collector.add_line('warning', live_warning)
        warnings.warn(live_warning, RuntimeWarning, stacklevel=2)
    source = None   # Origin of the run in the run history
    spec_issues, setup_failure = [], None   # setup_failure: message of a run that cannot start
    try:
        input_spec = _as_spec(spec)
    except ValueError as exc:   # invalid model content: a model error in the report (OSError / TypeError propagate)
        if out_dir is None:
            raise
        input_spec = None
        spec_issues = [Issue('error', ('model',), error_message(exc))]
        setup_failure = f'invalid model: {spec_issues[0].message}'
        collector.add_line('error', setup_failure)
    if input_spec is not None:
        _apply_backend(input_spec, backend)   # a bad value is a validation error of the build
        try:
            apply_parameters(input_spec, parameters)
        except KeyError as exc:   # unknown parameter name: a model error at ('parameters',)
            if out_dir is None:
                raise
            input_spec = None
            spec_issues = [Issue('error', ('parameters',), error_message(exc))]
            setup_failure = f'invalid parameter override: {spec_issues[0].message}'
            collector.add_line('error', setup_failure)
        else:
            source = _history_origin(input_spec, _model_file(spec) if history is True else history or None)
            if html:
                input_spec = with_gui_run_features(input_spec, get_registry())
    if out_dir is not None:   # stays when the system kills the run: 'show' then tells how far it came
        collector.status_file = RunStatus(out_dir, None if input_spec is None else input_spec.title,
                                          _model_file(spec), max_wall_time,
                                          lambda text: collector.add_line('warning', text))
    budget_error = _log_device(collector, solver_backend(input_spec) if input_spec is not None
                               else default_backend_name())
    if budget_error is not None and setup_failure is None:   # never run without a pool limit
        if out_dir is None:
            raise RuntimeError(budget_error)
        spec_issues, setup_failure = [Issue('error', ('model',), budget_error)], budget_error
    written_files = {}   # summary 'files' key -> name of each file save_results wrote in this run
    recorder, tracker = _BuildRecorder(collector), _SessionTracker()
    results, interrupted = None, None
    try:
        session = None
        if setup_failure is None:
            session, timed_out = _execute_study(input_spec, collector, recorder, tracker, max_wall_time, wall_start,
                                                snapshots, timing, timing_runs)
            status, message, traceback_text = _final_status(collector, timed_out, max_wall_time)
        else:
            status, message, traceback_text = 'failed', setup_failure, ''
        wall_time = time.perf_counter() - wall_start
        never_built = collector.built_summary is None
        if out_dir is None and status == 'failed' and (never_built or raise_on_failure is not False):
            _add_to_history(source, {'status': status, 'run_times': getattr(collector.final_event, 'run_times', None)},
                            input_spec)
            _raise_failure(session, collector, recorder, message, traceback_text)
        results = Results(status, input_spec, out_dir, session, collector.built_summary, collector.lines,
                          log_start=wall_start)
        final = collector.final_event
        issues = spec_issues or ([] if collector.build_failure is None else list(collector.build_failure.issues))
        outcome = _RunOutcome(status, message, traceback_text,
                              final.summary if isinstance(final, StudyFinished) else None, issues,
                              _model_file(spec), wall_time, final.run_times if isinstance(final, StudyFailed) else None,
                              final.memory_shortage if isinstance(final, StudyFailed) else None)
        collector.new_stage('figures and files')
        _post_run(results, outcome, collector, figures, save_arrays, written_files, html,
                  raises=out_dir is None and raise_on_failure is not False)
        _add_to_history(source, results._data.summary, input_spec)
    except KeyboardInterrupt as exc:
        gpu_memory.drop_exception_frames(exc)
        interrupted = exc
    except BaseException as exc:   # no report: the process may live on (a notebook), so the file must say so
        if collector.status_file is not None:
            shortage = shortage_of(exc)
            collector.status_file.ended(_error_text(exc), None if shortage is None else shortage.record())
        raise
    if interrupted is not None:
        _after_interrupt(collector, tracker, results, out_dir, written_files)
        raise interrupted
    if results.status in {None: ('failed',), True: ('failed', 'partial'), False: ()}[raise_on_failure]:
        results.close()   # nobody else will: the exception keeps its host copies only
        summary = results.summary()
        error = _run_error(_shortage(summary.get('memory_shortage')),
                           summary.get('message') or f'the run ended {results.status}',
                           summary.get('traceback') or outcome.traceback, collector.warnings, collector.errors, results)
        if out_dir is not None:
            error.add_note(f'The report of the run is in {out_dir}; raise_on_failure=False returns its Results '
                           'instead of raising.')
        raise error
    return results


def _history_origin(spec, file):
    """times_report.history_store.Origin of a run of the model `file`; None without one or while the history is off."""
    if file is None:
        return None
    from ..times_report import history_store
    source = history_store.origin(spec, file)
    if source is not None:
        history_store.prepare()
    return source


def _add_to_history(source, summary, spec):
    """Add an ended run to the run history; a history that cannot be written costs a warning, never the run."""
    if source is None:
        return
    from ..times_report import history_store
    try:
        history_store.add_run(source, summary, {item.name: item.type for item in spec.physics}, 'run')
    except Exception as exc:
        warnings.warn(f'this run is not in the run history: {_error_text(exc)}', RuntimeWarning, stacklevel=3)


def _session_gpu_bytes(results):
    """GPU bytes [B] a Results' session holds, None when its build summary does not say."""
    summary = results.build_summary
    return None if summary is None else summary.session_gpu_bytes


def _live_results_warning():
    """Warning text when earlier api Results still hold GPU sessions (they stay allocated during this build), else
    None; sessions known to hold 0 B on the GPU (cpu runs) do not count."""
    live_results = [results for results in list(_LIVE_RESULTS) if results.is_live and _session_gpu_bytes(results) != 0]
    if not live_results:
        return None
    known_bytes = [_session_gpu_bytes(results) for results in live_results if _session_gpu_bytes(results) is not None]
    memory_text = f', {gpu_memory.format_bytes(sum(known_bytes))} on the GPU' if known_bytes else ''
    return (f'{len(live_results)} earlier Results still hold a GPU session{memory_text}, which stays allocated '
            f'while this run builds (r = run(...) in a loop frees the old r only after the new run); close() them '
            f'first or use "with run(...) as r:"')


@dataclass
class _RunOutcome:
    """What run_study left behind, before the post-run stage turns it into the report."""
    status: str                 # 'completed' | 'partial' | 'timeout' | 'cancelled' | 'failed'
    message: str
    traceback: str
    study_summary: dict | None  # StudyFinished.summary
    issues: list                # Issue of the last failed build (or of the invalid spec)
    model_file: str | None
    wall_time: float
    failed_run_times: dict | None = None   # StudyFailed.run_times (core.run_times)
    failed_shortage: MemoryShortage | None = None   # StudyFailed.memory_shortage


class _Collector:
    """emit target of run(): log.txt lines, warning / error texts, the last Built summary and BuildFailed and the final
    StudyFinished / StudyFailed; every event except LiveFrame / LiveResults goes to progress (dropped if it raises)."""

    def __init__(self, progress, start):
        self.progress = progress
        self.start = start                  # perf_counter of the run start (log elapsed times)
        self.lines = []
        self.warnings = []
        self.error_lines = []
        self.logged_tracebacks = set()
        self.built_summary = None
        self.build_failure = None
        self.final_event = None
        self.status_file = None             # io.run_status.RunStatus of a run with out_dir
        self.sweep_text = ''

    def new_stage(self, name, percent=None):
        if self.status_file is not None:
            self.status_file.stage(name, percent)

    @property
    def errors(self):
        """The error texts so far, each different error once (study.distinct_errors)."""
        return distinct_errors(self.error_lines)

    def add_line(self, level, message):
        """One '[elapsed] [level] message' log line; warnings and errors are also kept as text. An error that quotes
        the error line before it ('study failed: build failed: ...') refers to it instead of repeating it."""
        text = message
        if level == 'error':
            if self.error_lines and self.error_lines[-1] in message:
                text = message.replace(self.error_lines[-1], 'the error above')
            self.error_lines.append(message)
        elif level == 'warning':
            self.warnings.append(message)
        self.lines.append(_log_line(self.start, level, text))
        if self.status_file is not None:
            self.status_file.log(level, text)

    def _progress_stage(self, event):
        """The stage a Progress event names, for the status file."""
        named = 0 <= event.stage_index < len(event.stages)
        stage = 'build' if event.building else event.stages[event.stage_index] if named else 'study'
        fraction = event.fraction if event.stage_fraction is None else event.stage_fraction
        self.new_stage(self.sweep_text + stage, None if event.building else 100.0 * fraction)

    def add_detail(self, text):
        """Multi-line detail (issues, traceback) indented under the previous line."""
        self.lines.extend(f'    {line}' for line in text.rstrip('\n').split('\n'))

    def add_traceback(self, text):
        """The traceback of a failure as detail, unless the log has it already (a study that fails with its build)."""
        if text and text not in self.logged_tracebacks:
            self.logged_tracebacks.add(text)
            self.add_detail(text)

    def emit(self, event):
        if isinstance(event, LogEvent):
            self.warnings[:] = [text for text in self.warnings if text not in event.replaces]
            self.add_line(event.level, event.message)
        elif isinstance(event, Built):
            self.built_summary = event.summary
            self.new_stage('start of the study')
            self.add_line('info', _built_text(event.summary))
        elif isinstance(event, BuildFailed):
            self.build_failure = event
            self.add_line('error', f'build failed: {event.message}')
            for issue in event.issues:
                text = f'{node_label(issue.path)}: {issue.message}'
                if text not in event.message:   # a ModelError quotes its issues
                    self.add_detail(f'[{issue.level}] {text}')
            self.add_traceback(event.traceback)
        elif isinstance(event, SweepStep):
            self.sweep_text = f'{event}, '
            self.new_stage(f'{self.sweep_text}build')
            self.add_line('info', str(event))
        elif isinstance(event, StudyStarted):
            self.add_line('info', str(event))
        elif isinstance(event, Progress):
            self._progress_stage(event)
        elif isinstance(event, StudyFinished):
            self.final_event = event
            self.add_line('info', str(event))
        elif isinstance(event, StudyFailed):
            self.final_event = event
            self.add_line('error', f'study failed: {event.message}')
            self.add_traceback(event.traceback)
        if self.progress is not None and not isinstance(event, (LiveFrame, LiveResults)):
            try:
                self.progress(event)
            except Exception as exc:   # e.g. a closed stdout pipe: must not end the run; text only (no exc kept)
                self.progress = None
                self.add_line('warning', f'progress callback failed: {_error_text(exc)}; progress disabled')


class ProgressPrinter:
    """run() progress callback (also the CLI's): build, log and sweep events at once, Progress lines at most every
    period s of wall time, to stream (None: sys.stdout at each print)."""

    def __init__(self, stream=None, period=2.0):
        self.stream = stream
        self.period = float(period)
        self._last_progress = -math.inf

    def __call__(self, event):
        if isinstance(event, Progress):
            now = time.perf_counter()
            if now - self._last_progress < self.period:
                return
            self._last_progress = now
        elif not isinstance(event, (LogEvent, Built, BuildFailed, SweepStep)):   # the run's report tells the rest
            return
        print(event, file=sys.stdout if self.stream is None else self.stream, flush=True)


class _BuildRecorder:
    """build callback of run_study: model.builder.build that keeps the last failure's exception with its frames
    cleared (no GPU arrays) for run() to re-raise, then re-raises it."""

    def __init__(self, collector):
        self.exception = None
        self.collector = collector

    def _note_memory(self, spec, estimates):
        """The memory estimate of the build into the status file."""
        if self.collector.status_file is not None and estimates.memory is not None:
            held = backend_memory(spec, estimates.memory)
            on_gpu = solver_backend(spec) != 'cpu'
            self.collector.status_file.memory_estimate(held.host, held.device_peak if on_gpu else None,
                                                       estimates.memory_budget if on_gpu else None)

    def __call__(self, spec, registry=None, log=None, **options):
        try:   # options: build keywords such as live_parameters (a reused sweep build)
            return build_model(spec, registry=registry, log=log,
                               on_estimates=lambda estimates: self._note_memory(spec, estimates), **options)
        except Exception as exc:
            gpu_memory.drop_exception_frames(exc)
            self.exception = exc
            raise


class _SessionTracker:
    """on_session callback of run_study: remembers the newest session (never closes it)."""

    def __init__(self):
        self.session = None

    def __call__(self, session):
        self.session = session


def _execute_study(input_spec, collector, recorder, tracker, max_wall_time, wall_start, snapshots=True,
                   timing='basic', timing_runs=1):
    """run_study on a copy with live output off (snapshots False: final state only) -> (session or None, timed_out);
    its service cancels the study once max_wall_time has passed (checked at every study checkpoint, so not during a
    build)."""
    run_spec = input_spec.copy()
    _disable_live_output(run_spec)
    if not snapshots:
        _final_state_only(run_spec)
    # emit drops LiveResults headless: never build them; snapshot solutions are for the GUI's field browsing only
    control = RunControl(live_results=False, keep_solutions=False, timing=timing, timing_runs=timing_runs)
    timed_out = False

    def stop_after_max_wall_time():
        nonlocal timed_out
        if not timed_out and time.perf_counter() - wall_start > max_wall_time:
            timed_out = True
            control.cancel()

    session = run_study(run_spec, collector.emit, control, build=recorder,
                        service=None if max_wall_time is None else stop_after_max_wall_time, on_session=tracker)
    if timed_out:
        collector.add_line('warning', _timeout_text(max_wall_time))
    return session, timed_out


def _disable_live_output(run_spec):
    """study.LIVE_UPDATE_PARAM = 0 when the study type has that param (nobody watches live frames headless)."""
    try:
        study_type = get_registry().study_type(run_spec.study.type)
    except KeyError:   # run_study reports the unknown study type
        return
    if (isinstance(run_spec.study.settings, dict)
            and any(param.name == LIVE_UPDATE_PARAM.name for param in study_type.params)):
        run_spec.study.settings[LIVE_UPDATE_PARAM.name] = 0.0


def _final_state_only(run_spec, unset_only=False):
    """Write the study type's final_state_settings (only the final state stored) into run_spec; unset_only: only
    those the model leaves unset (the self-test default: a case asking for snapshots keeps them)."""
    try:
        study_type = get_registry().study_type(run_spec.study.type)
    except KeyError:   # run_study reports the unknown study type
        return
    if not isinstance(run_spec.study.settings, dict):
        return
    for name, value in study_type.final_state_settings.items():
        if not unset_only or name not in run_spec.study.settings:
            run_spec.study.settings[name] = value


def _final_status(collector, timed_out, max_wall_time):
    """(status, message, traceback text) from the final study event and the time-out flag; a finished sweep with
    failed values is 'partial'; an unconverged fixed point is noted in the message only."""
    final = collector.final_event
    if isinstance(final, StudyFinished):
        if final.summary.get('status') != 'cancelled':
            return (*_finished_status(final.summary), '')
        if timed_out:
            return 'timeout', _timeout_text(max_wall_time), ''
        return 'cancelled', 'the study was cancelled', ''
    if isinstance(final, StudyFailed):
        if timed_out:
            return 'timeout', f'{_timeout_text(max_wall_time)} ({final.message})', final.traceback
        return 'failed', final.message, final.traceback
    return 'failed', 'run_study ended without a final event', ''


def _finished_status(study_summary):
    """(status, message) of a study that finished uncancelled: 'partial' with failed sweep values or parameter sets,
    else 'completed'; an unconverged fixed point / refinement is noted in the message only."""
    sweep = study_summary.get('sweep')
    convergence_note = _unconverged_text(study_summary)
    if sweep is not None and sweep['failed']:
        return 'partial', '; '.join(filter(None, (_sweep_failure_text(sweep), _peak_failure_text(sweep),
                                                  convergence_note)))
    if sweep is not None and _peak_failure_text(sweep):   # the values are there, what was asked for is not
        return 'partial', '; '.join(filter(None, (_peak_failure_text(sweep), convergence_note)))
    parameter_study = study_summary.get('parameter_study')
    if parameter_study is not None:   # its message counts the failed and unconverged runs
        status = 'partial' if 'failed' in parameter_study['table']['status'] else 'completed'
        return status, f"parameter study: {parameter_study['message']}"
    return 'completed', convergence_note


def _timeout_text(max_wall_time):
    return f'stopped after max_wall_time = {max_wall_time:g} s; partial results'


def _sweep_failure_text(sweep):
    """'k/n sweep values failed' message of a partial sweep, naming the failed values and the first error."""
    failed_values = sweep['failed']
    value_text = ', '.join(f"{float(entry['value']):g}" for entry in failed_values)
    return (f"{len(failed_values)}/{len(sweep['values'])} sweep values failed ({sweep['parameter']} = {value_text}; "
            f"NaN / empty results); first error: {failed_values[0]['message']}")


def _peak_failure_text(sweep):
    """Why the peak search of a sweep (SweepSpec.peak_value) found no peak, else ''."""
    peak = sweep.get('peak')
    return f"peak search of {peak['value_name']}: {peak['error']}" if peak and 'error' in peak else ''


def _unconverged_text(study_summary):
    """'... did not converge ...' note of a finished study (study.run_convergence; sweep: the unconverged values) and
    the message of unconverged mesh refinement levels (S7.7 'convergence'), else ''."""
    sweep = study_summary.get('sweep')
    if sweep is not None:
        unconverged = [value for value, converged in zip(sweep['values'], sweep['converged']) if converged is False]
        if not unconverged:
            return ''
        return (f"the iteration did not converge for {len(unconverged)}/{len(sweep['values'])} sweep values "
                f"({sweep['parameter']} = {', '.join(f'{float(value):g}' for value in unconverged)}; sweep.converged)")
    notes = [f'{text}; results not converged' for text in run_convergence(study_summary)[1]]
    convergence = study_summary.get('convergence')
    if isinstance(convergence, dict) and not convergence.get('converged'):
        notes.append(f"mesh refinement: {convergence.get('message')}")
    return '; '.join(notes)


def _raise_failure(session, collector, recorder, message, traceback_text):
    """No out_dir and a failed run: close the session nobody will receive, then re-raise the failed build's own
    exception (frames cleared, the warnings as a note; a bare allocation failure as RunMemoryError) when no build
    succeeded, else raise RunError."""
    release_session(None, session, emit=collector.emit)
    if collector.built_summary is None and recorder.exception is not None:
        build_exception = recorder.exception
        gpu_memory.drop_exception_frames(build_exception)   # build_session's frame has finished since it was kept
        if collector.warnings:
            build_exception.add_note(_warnings_text(collector.warnings).lstrip())
        shortage = None if isinstance(build_exception, NotEnoughMemoryError) else shortage_of(build_exception)
        if shortage is None:
            raise build_exception
        raise _run_error(shortage, message, traceback_text, collector.warnings, collector.errors) from build_exception
    raise _run_error(getattr(collector.final_event, 'memory_shortage', None), message, traceback_text,
                     collector.warnings, collector.errors)


def _after_interrupt(collector, tracker, results, out_dir, written_files):
    """KeyboardInterrupt in run(): close the newest session, then (out_dir) write the minimal report, status
    'cancelled'."""
    session, tracker.session = tracker.session, None
    if results is not None:
        results.session = None
        _LIVE_RESULTS.discard(results)
    release_session(None, session, emit=collector.emit)
    collector.add_line('warning', 'interrupted by the user')
    if out_dir is not None:
        figure_files = [] if results is None else results._data.figure_files
        _write_fallback_report(out_dir, 'cancelled', 'interrupted by the user', collector.errors, '',
                               written_files, figure_files, collector.lines)


def _log_device(collector, backend='gpu'):
    """Recompute the GPU budget (other programs take and free memory between runs) and log the device line; returns
    the budget failure text (logged as an error: the run must not start), else None. backend 'cpu': the host RAM
    line only (no GPU budget, no driver query)."""
    if backend == 'cpu':
        collector.add_line('info', f'CPU backend: {gpu_memory.format_bytes(host_memory.available_bytes())} host '
                                   'memory available')
        return None
    try:
        gpu_memory.set_budget()
    except Exception as exc:
        budget_error = f'GPU memory budget not set: {_error_text(exc)}'
        collector.add_line('error', budget_error)
        return budget_error
    try:
        info = gpu_memory.budget_device_info()   # set_budget's memory numbers: one driver memory query per run
    except Exception as exc:   # informational line; the build reports a real GPU problem itself
        collector.add_line('warning', f'GPU query failed: {_error_text(exc)}')
        return None
    collector.add_line('info', f'GPU {info.name}: {gpu_memory.format_bytes(info.total_bytes)} total, '
                               f'{gpu_memory.format_bytes(info.free_bytes)} free; memory budget '
                               f'{gpu_memory.format_bytes(gpu_memory.budget_bytes())}')
    return None


# ---- post-run stage: summary, host cache, figures, save ----
def _post_run(results, outcome, collector, figures, save_arrays, written_files, html=False, raises=False):
    """Summary + host cache, figures, web page and save. A failure here becomes a minimal summary (with out_dir its
    summary.json + log.txt) of status 'failed'; raises: it propagates after the session was closed."""
    out_dir = results.out_dir
    stage_exception, failure_text, failure_traceback, shortage = None, None, '', None
    try:
        # save() and, without out_dir, the caller's close() would stack them anyway: fetch every frequency once
        stack_dft = save_arrays
        results._data.summary = _run_summary(results, outcome, collector, stack_dft)
        if figures:
            _render_figures(results, collector)
        if html:
            _write_web_page(results, collector, html)
        if out_dir is not None:
            results._save(out_dir, save_arrays, written_files)
    except Exception as exc:
        if raises:
            gpu_memory.drop_exception_frames(exc)
            stage_exception = exc
        else:   # text only: the session stays usable for the returned Results
            failure_text = f'post-run failure: {_error_text(exc)}'
            failure_traceback, shortage = traceback.format_exc(), shortage_of(exc)
    if stage_exception is not None:
        results._close(copy_to_host=False)   # nobody receives this Results
        raise stage_exception
    if failure_text is not None:   # incomplete report: status failed (exit 1), the study's own status in message
        collector.add_line('error', failure_text)
        study_text = f'the study ended {outcome.status}' + (f' ({outcome.message})' if outcome.message else '')
        results.status = 'failed'
        results._data.summary = _write_fallback_report(out_dir, 'failed', f'{failure_text}; {study_text}',
                                                       collector.errors, failure_traceback, written_files,
                                                       results._data.figure_files, collector.lines, shortage)


def save_session_run(directory, spec, session, build_summary, study_summary, log_entries, model_file=None,
                     save_arrays=True) -> str:
    """Write the run directory run(out_dir=) would (summary.json, log.txt, model.json, results.npz, meshes.npz) of a
    live session its caller built and ran (the GUI worker, on its thread); the session stays open. log_entries =
    [(clock text, level, message)]; returns the directory."""
    with _session_results(spec, session, build_summary, study_summary, log_entries, model_file,
                          save_arrays) as results:
        results._save(Path(directory), save_arrays, {})
    return str(directory)


def export_session_html(path, what, spec, session, build_summary, study_summary, log_entries, model_file=None,
                        physics=None, geometry=True, planes=None, figure=None, fields=None, max_bytes=None,
                        sweep_index=None, run=None) -> str:
    """Write the web page of Results.export_html(path, what, physics, geometry=, planes=, figure=, fields=,
    max_bytes=, sweep_index=, run=) for a live session its caller built and ran (the GUI worker, on its thread); the session stays open.
    Other arguments as save_session_run; returns the written path."""
    with _session_results(spec, session, build_summary, study_summary, log_entries, model_file, False) as results:
        return results.export_html(path, what, physics=physics, geometry=geometry, planes=planes, figure=figure,
                                   fields=fields, max_bytes=max_bytes, sweep_index=sweep_index, run=run)


def session_run_data(spec, session, build_summary, study_summary, log_entries, model_file=None):
    """ResultsData (io.results_io) of what save_session_run would write, kept in memory (no file, no meshes): the
    summary.json dict, the stored fields, feature / sweep / sector results, snapshots and spec of a live session its
    caller built and ran (the GUI worker, on its thread: the browser's Compare runs 'This run'); the session stays
    open. Arguments as save_session_run."""
    from ..io.results_io import ResultsData
    with _session_results(spec, session, build_summary, study_summary, log_entries, model_file, False) as results:
        data = results._data
        return ResultsData(summary=data.summary, fields=dict(data.fields), results=dict(data.results),
                           sweep_results=list(data.sweep_results), sector_results=list(data.sector_results),
                           sector_combined_results=dict(data.sector_combined_results),
                           snapshots=list(data.snapshots), pictures=dict(data.pictures),
                           log_lines=list(data.log_lines), spec=spec)


@contextlib.contextmanager
def _session_results(spec, session, build_summary, study_summary, log_entries, model_file, stack_dft):
    """Results around a caller's live session with its summary (host cache: fields, results, sweep results,
    snapshots) filled as a run's; the session is never closed here."""
    if study_summary is None:
        raise ValueError('no finished study: compute first (a build alone has no results)')
    collector = _Collector(None, time.perf_counter())
    for clock, level, message in log_entries:
        collector.lines.append(f'{clock} [{level}] {message}')
        if level in ('warning', 'error'):
            (collector.warnings if level == 'warning' else collector.error_lines).append(message)
    if study_summary.get('status') == 'cancelled':
        status, message = 'cancelled', 'the study was cancelled'
    else:
        status, message = _finished_status(study_summary)
    build_seconds = math.nan if build_summary is None else float(build_summary.build_seconds)
    wall_time = build_seconds + float(study_summary.get('wall_time', math.nan))
    results = Results(status, spec, None, session, build_summary, collector.lines)
    try:
        outcome = _RunOutcome(status, message, '', study_summary, [], model_file, wall_time)
        results._data.summary = _run_summary(results, outcome, collector, stack_dft)
        yield results
    finally:
        results.session = None   # the caller's session: never closed here
        _LIVE_RESULTS.discard(results)


def _run_summary(results, outcome, collector, stack_dft):
    """summary.json content of a run; fills the host cache (fields, results, sweep results, snapshots) on the way
    (stack_dft: the DFT 'intensity_all' too)."""
    session, data, build_summary, spec = results.session, results._data, results.build_summary, results.spec
    study_summary = outcome.study_summary
    study = study_summary or {}   # its .get reads None / defaults without a study summary
    if study_summary is not None:
        stored_keys = list(study_summary.get('stored_fields', []))
    elif session is not None:   # failed run with a live session: each physics' primary field
        stored_keys = _primary_field_keys(session)
    else:
        stored_keys = []
    unsolved = {} if session is None else {physics: text for physics in session.physics   # a run that ended early
                                           if (text := results._unsolved_text(physics))}
    for text in unsolved.values():   # its zeros are no result
        collector.add_line('info', f'summary: {text}; its fields and results are left out, derived values are NaN')
    stored_keys = [key for key in stored_keys if key.partition('.')[0] not in unsolved]
    data.snapshots = [] if session is None else list(session.snapshots)
    field_digests = {} if session is None else _field_digests(results, stored_keys, collector)
    not_applicable = {}
    result_digests = ({} if session is None or build_summary is None
                      else _result_digests(session, build_summary.feature_results, data.results, stack_dft,
                                           collector, unsolved, results._left_out, not_applicable))
    sweep = study.get('sweep')
    if sweep is not None:
        data.sweep_results = list(sweep['results'])
        data.case_snapshots = [list(snapshots) for snapshots in sweep.get('snapshots') or []]
    elif study.get('run_snapshots'):
        data.case_snapshots = [list(snapshots) for snapshots in study['run_snapshots']]
    sectors = study.get('parity_sectors')
    if sectors is not None:
        data.sector_results = list(sectors['results'])
        data.sector_combined_results = dict(sectors.get('combined_results') or {})
    data.meshes = {} if session is None else session.mesh_arrays()   # S7.2: meshes.npz
    mesh_records = study.get('meshes')
    stored_meshes = study.get('field_meshes')
    if session is not None:
        mesh_records = session.mesh_records() if mesh_records is None else mesh_records
        stored_meshes = field_meshes(session, stored_keys) if stored_meshes is None else stored_meshes
    no_curves = spec is None or study_summary is None
    curve_errors, sweep_curve_errors = ({}, {}) if no_curves else _curve_errors(results, sweep, study_summary)
    if study_summary is not None:
        t_end = study_summary.get('t_end')
    else:
        t_end = None if session is None else session.time
    # before the dict: their failed digests log warnings, which summary 'warnings' must hold
    sweep_record = None if sweep is None else _sweep_record(sweep, sweep_curve_errors, collector)
    sector_record = None if sectors is None else _sector_record(sectors, collector)
    if session is not None:   # so do the results themselves; a GUI's log may miss what they told after the run
        tell_result_warnings(session, data.results)
        known = {text.rstrip() for text in collector.warnings}
        for text in [] if session.warning_log is None else session.warning_log.warnings:
            if text.rstrip() not in known:
                collector.add_line('warning', text)
    conservation = _conservation(results, outcome, collector)   # may turn the status 'failed': before the dict
    shortage = _memory_shortage(outcome)
    summary = {
        'open_sol_version': __version__,
        'status': outcome.status,
        'message': outcome.message,
        'model': {'title': None if spec is None else spec.title, 'file': outcome.model_file,
                  'study_type': None if spec is None else spec.study.type},
        'wall_time': outcome.wall_time,
        'build': _build_record(build_summary),
        'build_seconds_total': study.get('build_seconds_total'),
        'study_seconds': study.get('study_seconds'),
        'results_seconds': study.get('results_seconds'),
        'solvers': dict(study.get('solvers', {})),
        'run_memory': study.get('run_memory'),
        'external_memory': study.get('external_memory'),
        'phase_memory': study.get('phase_memory'),
        'time_check': study.get('time_check'),
        'run_times': study.get('run_times', outcome.failed_run_times),
        'parameters': None if study_summary is None else _recorded_parameters(study_summary),
        'sweep_index': study.get('sweep_index'),
        'ticks': study.get('ticks'),
        'tick_unit': study.get('tick_unit'),
        't_end': t_end,
        'warnings': list(collector.warnings),
        'errors': list(collector.errors),
        'issues': [_issue_record(issue) for issue in outcome.issues],
        'traceback': outcome.traceback,
        'memory_shortage': None if shortage is None else shortage.record(),
        'memory': _memory_record(build_summary),
        'failed_build_memory': None if collector.build_failure is None else collector.build_failure.build_memory,
        'derived': dict.fromkeys(study.get('derived', {}), math.nan) if unsolved else dict(study.get('derived', {})),
        'derived_units': {} if study_summary is None else derived_units(
            spec, {'fields': field_digests, 'results': result_digests}),
        'derived_reference': dict(study.get('derived_reference', {})),
        'derived_error': {} if unsolved else dict(study.get('derived_error', {})),
        'curve_error': curve_errors,
        'derived_curves': {} if no_curves else _derived_curve_records(results),
        'conservation': conservation,
        'fixed_point': study.get('fixed_point'),
        'derived_series': study.get('derived_series'),
        'derived_extremes': dict(study.get('derived_extremes') or {}),
        'sweep': sweep_record,
        'parity_sectors': sector_record,
        'stored_fields': stored_keys,
        'meshes': mesh_records or [],
        'field_meshes': dict(stored_meshes or {}),
        'stored_cuts': list(study.get('stored_cuts') or []),
        'arrays': None,   # how to read them: set by results_io.save_results
        'fields': field_digests,
        'results': result_digests,
        'results_not_applicable': not_applicable,
        'snapshot_times': [float(snapshot.time) for snapshot in data.snapshots],
        'snapshot_labels': [snapshot.label for snapshot in data.snapshots],
    }
    if study.get('wavelengths') is not None:   # frequency_domain
        summary['wavelengths'] = [float(wavelength) for wavelength in study_summary['wavelengths']]
        summary['harmonic_pulse'] = study_summary.get('harmonic_pulse')   # harmonic FDTD pulse statistics or None
        if study_summary.get('wavelength_fixed_points') is not None:   # coupled wavelength scan
            summary['wavelength_fixed_points'] = list(study_summary['wavelength_fixed_points'])
    for key in _STUDY_SUMMARY_KEYS:   # study-specific records (describe('results'))
        if study.get(key) is not None:
            summary[key] = json_safe(study[key])
    summary['files'] = None   # set by results_io.save_results
    return summary


def _memory_shortage(outcome):
    """MemoryShortage of a run that only too little memory stopped, wholly ('failed') or in every one of its lost
    values ('partial'); else None."""
    if outcome.status == 'failed':
        return outcome.failed_shortage
    if outcome.status != 'partial':
        return None
    sweep, report = (outcome.study_summary.get(key) for key in ('sweep', 'parameter_study'))
    if sweep is not None:
        records = [entry['memory_shortage'] for entry in sweep['failed']]
    else:
        table = report['table']
        records = [record for status, record in zip(table['status'], table['memory_shortage']) if status == 'failed']
    return worst_shortage(map(_shortage, records))


def _shortage(record):
    """The MemoryShortage of its record; None for None."""
    return None if record is None else MemoryShortage(**record)


def _conservation(results, outcome, collector):
    """summary.json 'conservation' (model.conservation) of a run that finished ('completed' | 'partial' | 'timeout';
    else None): each check above its threshold is a warning line, above its failure threshold an error line that
    turns a completed / partial run 'failed' (outcome and results). A record that cannot be judged gives an error
    line and status 'error', checks that raise as a whole {status 'error', error} and an error line; the run status is
    then unchanged."""
    if outcome.status not in ('completed', 'partial', 'timeout'):
        return None
    data = results._data
    try:
        record = conservation_record(results.session, results.spec, data.results, data.sweep_results)
    except Exception as exc:   # text only: a broken check must not cost the report
        if gpu_memory.is_out_of_memory(exc):
            raise exc
        text = _error_text(exc)
        collector.add_line('error', f'conservation checks failed to run ({text})')
        return {'status': 'error', 'error': text, 'checks': [], 'skipped': []}
    warning_texts, failure_texts, error_texts = conservation_messages(record)
    for text in warning_texts:
        collector.add_line('warning', text)
    for text in (*failure_texts, *error_texts):
        collector.add_line('error', text)
    if failure_texts and outcome.status in ('completed', 'partial'):
        failed_text = f'{len(failure_texts)} conservation check(s) failed: {failure_texts[0]}'
        outcome.message = '; '.join(filter(None, (failed_text, outcome.message)))
        outcome.status = results.status = 'failed'
    return json_safe(record)


def _field_digests(results, keys, collector):
    """'physics.component' -> field_digest (or {'error'}, logged as a warning; a GPU OOM raises) of each key; the
    host FieldRecords go into the host cache of results."""
    session, records, digests = results.session, results._data.fields, {}
    for key in keys:
        try:
            physics, _, component = key.partition('.')
            records[key] = _host_field_record(session, physics, component)
            region = session.field_range(component, physics)
            digests[key] = json_safe(field_digest(records[key], region))
        except Exception as exc:   # one failing field must not cost the rest of the report; text only
            digests[key] = {'error': _digest_failure(collector, f'field {key}', exc)}
            continue
        if records[key].plane is not None:
            try:
                digests[key].update(json_safe(_picture_digest(results, key, records[key], region, digests[key])))
            except Exception as exc:
                _digest_failure(collector, f'cut planes of {key}', exc)
    return digests


def _picture_digest(results, key, record, region, digest):
    """What a 3D field digest says about its pictures: 'pictures' (api.field_pictures), and where the stored cut has no
    value of the field the statistics of the first picture instead, with 'stored_plane'."""
    pictures = run_pictures(results, key, record, region)
    shown = [] if digest['abs_max'] is not None else shown_cuts(results, key, pictures)[0]
    if not shown or tuple(shown[0].plane) == tuple(record.plane):
        return {'pictures': pictures}
    beside = None if region is None else {**region, 'cut_outside': False}
    return {**field_digest(picture_record(results.session, shown[0]), beside), 'pictures': pictures,
            'stored_plane': digest['plane']}


def _digest_failure(collector, what, exc):
    """Error text of a failed summary digest, logged as one warning line; a GPU OOM re-raises (the device state is
    the run's problem, not one digest's)."""
    if gpu_memory.is_out_of_memory(exc):
        raise exc
    text = _error_text(exc)
    collector.add_line('warning', f'summary: {what} not digested ({text})')
    return text


def _result_digests(session, feature_results, results, stack_dft, collector, unsolved, left_out,
                    not_applicable):
    """'physics.feature' -> result_digest (or {'kind', 'error'}, logged as a warning; a GPU OOM raises); the host
    result dicts go into results. A result this study does not solve for (ResultNotSolved) is left out with an info
    line, unless the sweep has told it; so are the results of the `unsolved` physics {name: why}. left_out receives
    why each key is not in results, not_applicable {key: {'kind', 'filled_by': study types, 'effect': what the feature
    does here or ''}} of those another study type fills (ResultNotApplicable). dft_fields: stack_dft stacks
    'intensity_all' now and takes the maxima from it, else fetches them one frequency at a time."""
    digests = {}
    for physics, feature, kind in feature_results:
        key = f'{physics}.{feature}'
        if physics in unsolved:
            left_out[key] = unsolved[physics]
            continue
        try:
            result = results[key] = session.feature_result(physics, feature)
            max_intensity = None
            if kind == 'dft_fields' and stack_dft:   # each frequency is fetched once (result_digest reads the stack)
                result['intensity_all'] = _dft_intensity_stack(session, physics, feature, result)
            elif kind == 'dft_fields':
                max_intensity = _dft_max_intensity(session, physics, feature, len(result['frequency']))
            digests[key] = json_safe(result_digest(result, max_intensity=max_intensity))
        except ResultNotSolved as exc:
            left_out[key] = str(exc)
            if isinstance(exc, ResultNotApplicable):
                not_applicable[key] = {'kind': kind, 'filled_by': list(exc.studies), 'effect': exc.effect}
            text = not_solved_text(key, exc)
            if not any(text in line for line in collector.lines):
                collector.add_line('info', f'summary: {text}; it is left out')
        except Exception as exc:   # one failing result must not cost the rest of the report; text only
            digests[key] = {'kind': kind, 'error': _digest_failure(collector, f'result {key}', exc)}
            if key not in results:
                left_out[key] = digests[key]['error']
    return digests


def _recorded_parameters(study_summary):
    """{name: float} of the study summary's session parameters, or None when it recorded none."""
    recorded = study_summary.get('parameters')
    return None if recorded is None else {name: float(value) for name, value in recorded.items()}


def _curve_errors(results, sweep, study_summary):
    """(curve_error {name: {max, rms, n_points}}, sweep curve_error {name: [record per sweep value]}) of the spec's
    analytic curves: feature targets on the final results (and per sweep value), line targets on the field profile,
    sweep targets over the swept values; a curve that cannot be compared: NaN, n_points 0 and a note."""
    spec, data = results.spec, results._data
    parameters = built_parameters(spec, study_summary)
    final, per_value = {}, {}
    for curve in spec.analytic_curves:
        try:
            if curve.target == 'sweep':
                if sweep is None:
                    raise ValueError('the study has no sweep')
                final[curve.name] = curve_error(sweep_simulated(curve.series, sweep),
                                                sweep_curve_values(curve.expression, spec, sweep['values']),
                                                per_point=True)
            elif curve.target == 'line':
                profile = results._line_profile(curve, parameters)
                final[curve.name] = curve_error(profile.samples, line_cell_curve_values(
                    curve.expression, parameters, profile.start, profile.end, profile.centres, z=profile.height))
                if profile.note:
                    final[curve.name]['note'] = profile.note
            else:
                if curve.target not in data.results:
                    raise KeyError(f'no result {curve.target!r} in this run')
                final[curve.name] = curve_error(*feature_curve_samples(curve, data.results[curve.target], parameters))
        except Exception as exc:   # text only: one curve must not cost the summary
            final[curve.name] = _uncompared_curve(exc)
        if sweep is not None and curve.target not in ('sweep', 'line'):
            per_value[curve.name] = [_value_curve_error(curve, value_results.get(curve.target),
                                                        parameters_with(spec, sweep['parameter'], value))
                                     for value, value_results in zip(sweep['values'], sweep['results'])]
    return final, per_value


def _derived_curve_records(results):
    """summary.json 'derived_curves': {curve name: {plot, label, unit, x_label, x_unit, x, y (+ y_reference,
    curve_error with a reference)} or {plot, error}} over the final results (a sweep: its last value)."""
    records = {}
    for plot, xy, errors in results.derived_curves():
        for name, error in errors.items():
            records[name] = {'plot': plot, 'error': error}
        for name, series in ({} if xy is None else xy['curve_series']).items():
            record = {'plot': plot, 'label': series, 'unit': xy['series_units'][series], 'x_label': xy['x_label'],
                      'x_unit': xy['x_unit'], 'x': np.asarray(xy['x']).tolist(),
                      'y': np.asarray(xy['series'][series]).tolist()}
            if name in xy['curve_error']:   # analytic.derived_curve_plots: curves with a reference
                record['curve_error'] = xy['curve_error'][name]
                reference_series = xy['reference_series'].get(name)
                if reference_series is not None:
                    record['y_reference'] = np.asarray(xy['series'][reference_series]).tolist()
            records[name] = json_safe(record)
    return records


def _value_curve_error(curve, result, parameters):
    """curve_error record of a feature-target curve on one sweep value's result (None: the value failed)."""
    try:
        if result is None:
            raise KeyError(f'no result {curve.target!r} for this sweep value')
        return curve_error(*feature_curve_samples(curve, result, parameters))
    except Exception as exc:   # text only
        return _uncompared_curve(exc)


def _uncompared_curve(exc):
    return {'max': math.nan, 'rms': math.nan, 'n_points': 0, 'note': _error_text(exc)}


def _result_digest_list(results_per_run, collector, what):
    """[{key: result_digest or {kind, error}}] of a list of {'physics.feature': result dict} (sweep values, sectors;
    what(index) names an entry in the warning a failed digest logs; a GPU OOM raises)."""
    digests = []
    for index, run_results in enumerate(results_per_run):
        run_digests = {}
        for key, result in run_results.items():
            try:
                run_digests[key] = json_safe(result_digest(result))
            except Exception as exc:   # one failing digest must not cost the table; text only
                run_digests[key] = {'kind': result.get('kind'),
                                    'error': _digest_failure(collector, f'{what(index)} result {key}', exc)}
        digests.append(run_digests)
    return digests


def _sweep_record(sweep, curve_errors, collector):
    """summary.json 'sweep' block: parameter, values, derived (+ reference / error) columns, per-value curve errors and
    result digests, failed values, per-value fixed-point convergence, derived series and the model build count (+
    sector_derived of a parity-sector sweep, snapshot_times / snapshot_labels per value with keep_fields)."""
    kept = sweep.get('snapshots')
    kept_record = {} if kept is None else {
        'snapshot_times': [[float(snapshot.time) for snapshot in snapshots] for snapshots in kept],
        'snapshot_labels': [[snapshot.label for snapshot in snapshots] for snapshots in kept]}
    return {'parameter': sweep['parameter'], 'values': [float(value) for value in sweep['values']],
            'derived': {name: list(values) for name, values in sweep['derived'].items()},
            'reference': {name: list(values) for name, values in sweep.get('reference', {}).items()},
            'error': {name: list(values) for name, values in sweep.get('error', {}).items()},
            'curve_error': curve_errors,
            'results': _result_digest_list(sweep['results'], collector, lambda index: f'sweep value {index}'),
            'failed': [{'index': entry['index'], 'value': float(entry['value']), 'message': entry['message'],
                        'memory_shortage': entry['memory_shortage']} for entry in sweep['failed']],
            'converged': list(sweep['converged']),
            'derived_series': list(sweep.get('derived_series') or []),
            'derived_extremes': list(sweep.get('derived_extremes') or []), **kept_record,
            **({'resonance_window': list(sweep['resonance_window'])} if 'resonance_window' in sweep else {}),
            **({'builds': int(sweep['builds'])} if 'builds' in sweep else {}),
            **({'continued': True} if sweep.get('continued') else {}),
            **({'peak': dict(sweep['peak'])} if 'peak' in sweep else {}),
            **({'sector_derived': [{name: list(values) for name, values in per_value.items()}
                                   for per_value in sweep['sector_derived']]} if 'sector_derived' in sweep else {})}


def _sector_record(sectors, collector):
    """summary.json 'parity_sectors' block (model.study_sectors): mirror faces, sector labels / statuses, whether the
    derived values were combined, per-sector derived values, result digests (per sector and of the combined results)
    and the sector of every snapshot."""
    return {'faces': list(sectors['faces']), 'labels': list(sectors['labels']), 'status': list(sectors['status']),
            'combined': bool(sectors['combined']),
            'derived': {name: list(values) for name, values in sectors['derived'].items()},
            'results': _result_digest_list(sectors['results'], collector, lambda index: f'parity sector {index}'),
            'combined_results': _result_digest_list([sectors.get('combined_results') or {}], collector,
                                                    lambda index: 'combined parity sectors')[0],
            'snapshot_sectors': list(sectors['snapshot_sectors'])}


def _render_figures(results, collector):
    """figures/<key>.png of every saved field and feature result, figures/derived_<plot>.png per derived curve plot,
    derived_series.png, the sweep overlays (Results._sweep_figure_jobs) and a 3D run's scene_3d.png (needs out_dir);
    failures are logged, not raised."""
    data = results._data
    if results.out_dir is None:
        collector.add_line('warning', 'figures=True needs out_dir; no figures were written')
    else:
        for text in beside_texts(results):
            collector.add_line('warning', text)
        for key, render in results._figure_jobs():
            relative = f'figures/{key}.png'
            try:
                render(results.out_dir / relative)
            except Exception as exc:   # a figure must not cost the report
                collector.add_line('warning', f'{relative} not written: {_error_text(exc)}')
            else:
                data.figure_files.append(relative)
    data.summary['warnings'] = list(collector.warnings)


def _write_web_page(results, collector, html):
    """run(html=): the page of the run (api.run_page, Results.export_html without what), also of a failed one, to the path
    html, True: <out_dir>/<Results.page_file_name>; listed in summary files.pages. What the page shows coarser or not at
    all is logged, and a failure is, not raised."""
    data = results._data
    if html is True and results.out_dir is None:
        collector.add_line('warning', 'web page not written: html=True needs out_dir (or give a path)')
    else:
        try:
            path = Path(results.out_dir) / results.page_file_name() if html is True else Path(html)
            path.parent.mkdir(parents=True, exist_ok=True)      # the run directory is made by the save after this
            written, told = write_results_page(results, path)
        except Exception as exc:   # a page must not cost the report
            collector.add_line('warning', f'web page not written: {_error_text(exc)}')
        else:
            written = Path(written)
            inside = results.out_dir is not None and written.parent.resolve() == Path(results.out_dir).resolve()
            data.page_files.append(written.name if inside else str(written.resolve()))
            for level, text in told:
                collector.add_line(level, f'web page: {text}')
            collector.add_line('info', f'web page: {written}')
    data.summary['warnings'] = list(collector.warnings)


def _write_fallback_report(out_dir, status, message, errors, traceback_text, written_files, figure_files,
                           log_lines, shortage=None):
    """Minimal summary.json (plain values only) + log.txt after a post-run failure or an interrupt, returned; 'files'
    lists only what save_results wrote in this run. Never raises: an unwritable out_dir is noted in errors, files None.
    out_dir None: nothing is written."""
    files = {'summary': SUMMARY_FILE, 'log': LOG_FILE, 'arrays': written_files.get('arrays'),
             'meshes': written_files.get('meshes'), 'model': written_files.get('model'), 'figures': list(figure_files),
             'pages': []}
    summary = {'open_sol_version': __version__, 'status': status, 'message': message, 'errors': list(errors),
               'traceback': traceback_text, 'memory_shortage': None if shortage is None else shortage.record(),
               'files': None if out_dir is None else files}
    if out_dir is None:
        return summary
    try:   # log.txt first: summary.json names it
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / LOG_FILE).write_text(''.join(f'{line}\n' for line in log_lines), encoding='utf-8', newline='\n')
        write_json(out_dir / SUMMARY_FILE, summary)
        (out_dir / RUNNING_FILE).unlink(missing_ok=True)
    except Exception as exc:   # run() must still return its Results (or re-raise the interrupt), session intact
        summary['errors'].append(f'report not written to {out_dir}: {_error_text(exc)}')
        summary['files'] = None
    return summary


def _primary_field_keys(session):
    """'physics.component' of each physics' primary output field (its first one when none is marked primary)."""
    keys = []
    for physics in session.physics:
        info = primary_field_info(session.renderer(physics).field_infos.values())
        if info is not None:
            keys.append(f'{physics}.{info.name}')
    return keys


def _build_record(build_summary):
    """summary.json 'build' block of a BuildSummary (None before any successful build)."""
    if build_summary is None:
        return None
    return {'nx': build_summary.nx, 'ny': build_summary.ny, 'nz': build_summary.nz,
            'n_cells': build_summary.n_cells, 'dt': build_summary.dt, 'dx_min': build_summary.dx_min, 'dx_max': build_summary.dx_max,
            'npml_sides': dict(build_summary.npml_sides), 'build_seconds': build_summary.build_seconds,
            'gpu_bytes': build_summary.gpu_bytes, 'session_gpu_bytes': build_summary.session_gpu_bytes,
            'gpu_breakdown': [[owner, size] for owner, size in build_summary.gpu_breakdown],
            'stage_seconds': [[owner, seconds] for owner, seconds in build_summary.stage_seconds],
            'gpu_peak_bytes': build_summary.gpu_peak_bytes, 'gpu_budget': build_summary.gpu_budget,
            'gpu_estimate': build_summary.gpu_estimate}


def _memory_record(build_summary):
    """MemoryStatus.as_dict() + the last build's GPU bytes, or None when the driver query fails."""
    try:
        record = gpu_memory.memory_status().as_dict()
    except Exception:   # a report field: a failing query must not cost the summary
        return None
    record['build_gpu_bytes'] = None if build_summary is None else build_summary.gpu_bytes
    record['session_gpu_bytes'] = None if build_summary is None else build_summary.session_gpu_bytes
    return record


def _built_text(summary):
    """Log line of a Built event (session_gpu_bytes when known, else the process-wide pool use)."""
    time_step = 'no time stepping' if summary.dt is None else f'dt {summary.dt:.4g} s'
    gpu_bytes = summary.gpu_bytes if summary.session_gpu_bytes is None else summary.session_gpu_bytes
    return (f'built {cells_text(summary.nx, summary.ny, summary.nz, summary.n_cells)}, {time_step}, '
            f'{summary.build_seconds:.2f} s, GPU {gpu_memory.format_bytes(gpu_bytes)}')
