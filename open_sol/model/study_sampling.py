"""Run loop of a parameter study (StudySpec.parameter_study): one build and run per parameter set (random samples,
corners, a grid or a list: model.parameter_study), on the study loop's machinery (model.study); keeps the derived values
of every run and reports their spread and yield (summary 'parameter_study')."""
import math
from dataclasses import replace

from ..core import run_times
from ..core.gpu_memory import format_bytes
from ..core.memory_shortage import worst_shortage
from .reference_parameters import model_parameters
from .across_sweep import SWEEP_KEPT
from .kept_fields import KeptFields, kept_run_indices
from .parameter_study import RUN_STATES, missed_limits_text, report_message, resolve_parameter_study, study_report
from .schema import refusal_issue, resolve_values
from .study import (LogEvent, Progress, StudyFailed, _append_derived_row, _build_and_run, _build_takes_every_value,
                    _clamped_fraction, _collect_baseline, _drop_live_results, _emit_study_failed, _fail_sweep_setup,
                    _parity_sectors_requested, _record_failure, _reusable_parameters, _seed_warm_start,
                    _shortage_record, _take_values, _warm_start_state, lost_run_text, parameter_set_spec, release_session,
                    run_clock, run_convergence, run_inner_sweep, summed_runs)

_STAGE = 'Parameter study'
_TIME_CHECKED_RUNS = 20   # runs whose time check enters the summary (one merged item per run and phase)
_COMPLETED, _NOT_CONVERGED, _FAILED = RUN_STATES


def run_parameter_study(spec, registry, build, emit, control, service, on_session):
    """Run every parameter set -> the last computed run's summary + 'parameter_study' (its session stays live), or None
    after StudyFailed: the nominal run failed, or no run could be computed. Other failed runs are listed in the table
    and the loop goes on; a cancelled study reports the finished runs ('partial')."""
    try:
        parameters = model_parameters(spec)
        resolved, errors, _, refusals = resolve_parameter_study(spec, parameters)
        issues = [refusal_issue(spec, ('study',), text, consequence) for text, consequence in refusals]
        errors = errors + [issue.message for issue in issues if issue.level == 'error']
        if errors:
            raise ValueError('; '.join(errors))
        sectors = _parity_sectors_requested(spec, registry)
        study_values = resolve_values(registry.study_type(spec.study.type).params, spec.study.settings, parameters)
        live = _reusable_parameters(spec, registry, emit) if spec.study.parameter_study.reuse_build else frozenset()
    except Exception as exc:   # text only; reported through the build path with the node paths
        _fail_sweep_setup(spec, registry, build, emit, on_session, _record_failure(exc), what='parameter study')
        return None
    from .parallel_cases import opened_cases   # it imports this module
    with (_collect_baseline(on_session),
          opened_cases(spec, registry, build, emit, control, service, on_session) as cases):
        warm_start = bool(study_values.get('warm_start')) and not sectors and spec.study.sweep is None
        return _ParameterStudy(spec, resolved, sectors, warm_start, live,
                               registry, build, emit, control, service, on_session, cases).run()


def run_line(resolved, index) -> str:
    """Log line at the start of run `index`."""
    return (f'parameter study, run {index + 1}/{len(resolved.labels)} ({resolved.labels[index]}): '
            + ', '.join(f'{name} = {value:.8g}' for name, value in resolved.run_values(index).items()))


class _ParameterStudy:
    """The loop: one live session at a time, the table of the runs, the first failure and, with warm_start, the state
    that seeds the next build: always the nominal run's when there is one (the start then does not depend on the order
    of the runs), else the previous computed run's."""

    def __init__(self, spec, resolved, sectors, warm_start, live_parameters, registry, build, emit, control, service,
                 on_session, cases):
        self.spec, self.resolved, self.sectors, self.warm_start = spec, resolved, sectors, warm_start
        self.live_parameters, self.reuse_build = live_parameters, bool(live_parameters)
        self.registry, self.build, self.emit, self.control = registry, build, emit, control
        self.service, self.on_session, self.cases = service, on_session, cases
        self.count = len(resolved.labels)
        self.inner = spec.study.sweep is not None   # every run is a sweep, its values those across it
        self.values = spec.study_values()
        self.derived_names = [derived.name for derived in self.values]
        self.reference_names = [derived.name for derived in self.values if derived.reference is not None]
        self.table = {'label': [], 'kind': [], 'status': [], 'message': [], 'memory_shortage': [],
                      'parameters': {name: [] for name in resolved.names},
                      'derived': {name: [] for name in self.derived_names},
                      'reference': {name: [] for name in self.reference_names},
                      'error': {name: [] for name in self.reference_names}}
        self.session, self.reused_session, self.warm_state = None, None, None
        self.started, self.builds, self.runs = False, 0, []
        keep = spec.study.parameter_study.keep_fields is True   # of these runs the snapshots are kept
        self.kept_runs = kept_run_indices(self.count) if keep else []
        self.kept_sweeps = []                       # inner: [{'run', its sweep table without results}] of some runs
        self.kept_fields = KeptFields(lambda text: emit(LogEvent('warning', text)), 'run')
        self.snapshots = []                         # per row of the table: the kept host Snapshots
        self.summary, self.run_index = None, None   # of the last computed run
        self.last_live = False                      # the last run was computed: its session is the live one
        self.failure, self.out_of_memory = None, False
        self.shortages = []                         # MemoryShortage or None of every failed run
        self.wall_start = run_clock()               # Progress clock: pauses excluded

    def run(self):
        self.emit(LogEvent('info', f'parameter study: {self.count} runs over {", ".join(self.resolved.names)} '
                                   f'({self.resolved.method}'
                                   + (f', seed {self.resolved.seed})' if self.resolved.sampled else ')')))
        if 0 < len(self.kept_runs) < self.count:
            self.emit(LogEvent('info', f'parameter study: the stored fields are kept of {len(self.kept_runs)} evenly '
                                       f'chosen runs of the {self.count}, the derived values of all'))
        if self.inner:
            self.emit(LogEvent('info', f'parameter study: every run sweeps {self.spec.study.sweep.parameter} over '
                                       f'{len(self.spec.study.sweep.point_values())} values'))
        cancelled = False
        for index in range(self.count):
            taken, self.session = self.cases.take(index, self.session)   # of another process, or ahead of its turn
            if taken is not None:
                self.started = True
                taken.replay()
                self.builds += taken.builds
                summary, failure, live, snapshots = taken.summary, taken.failure, taken.live, taken.snapshots
            elif index > 0 and self.control.checkpoint_cancelled(self.service):
                cancelled = True
                break
            else:
                with run_times.pass_(f'run {index + 1}', reused_build=self.reused_session is not None):
                    summary, failure = self._run_set(index)
                live, snapshots = True, self.session.snapshots if failure is None and self.session is not None else ()
            if failure is not None:
                if self.inner and self.control.checkpoint_cancelled(self.service):   # before a point was computed
                    cancelled = True
                    break
                if self.resolved.kinds[index] == 'nominal':   # a model that fails as designed: nothing to study
                    if taken is not None and not live and self.session is not None:   # of a later run
                        release_session(self.on_session, self.session, self.emit)
                        self.session = None
                    _emit_study_failed(self.emit, failure, self.session, prefix='parameter study, nominal run: ')
                    return None
                self._failed(index, failure)
                continue
            self.summary, self.run_index, self.last_live = summary, index, live
            self._add_costs(index, summary)
            if summary['status'] == 'cancelled':   # a partial run is no row
                cancelled = True
                break
            self._computed(index, summary, snapshots)
        return self._finish(cancelled)

    def _run_set(self, index):
        """Build (or re-set the kept build) and run one parameter set -> (summary, None) or (None, _RunFailure); a
        non-OOM failed run's session stays in self.session."""
        values = self.resolved.run_values(index)
        run_spec = parameter_set_spec(self.spec, values)
        kept, warm_state = self.reused_session, self.warm_state
        run_emit = self._run_emit(index)
        self.emit(LogEvent('info', run_line(self.resolved, index)))
        if self.sectors:
            from .study_sectors import _merge_runs, _run_sectors   # it imports study's helpers, as this module
            outcome = _run_sectors(run_spec, self.registry, self.cases.build, run_emit, self.control, self.service,
                                   self.on_session, self.session, self.started)
            self.started, self.session = outcome.started, outcome.session
            self.builds += outcome.builds
            return (_merge_runs(run_spec, outcome, run_emit), None) if outcome.failure is None else (
                None, outcome.failure)

        if self.inner:
            outcome = run_inner_sweep(run_spec, self.registry, self.cases.build, run_emit, self.control, self.service,
                                      self.on_session, self.session, self.started)
            self.started, self.session = outcome.started, outcome.session
            self.builds += outcome.built
            return outcome.summary, outcome.failure

        def on_built(session):
            if _build_takes_every_value(session, self.spec, self.registry, self.live_parameters, self.emit):
                self.reused_session = session
            else:
                self.reuse_build, self.live_parameters = False, frozenset()

        def prepare(session):
            if kept is not None:   # the kept build takes this set: following values re-set, run records dropped
                _take_values(session, values, self.registry, self.live_parameters, self.emit)
            if warm_state is not None:
                _seed_warm_start(session, warm_state, self.emit, 0.0)

        def finish(session, summary):   # one state, no 'earlier' one: nothing is extrapolated between parameter sets
            keep = self.warm_start and summary['status'] != 'cancelled' and (
                self.warm_state is None or self.resolved.kinds[0] != 'nominal')
            return _warm_start_state(session, 0.0) if keep else self.warm_state

        outcome = _build_and_run(run_spec, self.registry, self.cases.build, self.emit, self.control, self.service,
                                 self.on_session, previous=self.session, started=self.started, kept=kept,
                                 live_parameters=self.live_parameters, on_built=on_built if self.reuse_build else None,
                                 prepare=prepare, finish=finish, run_emit=run_emit)
        self.started, self.session = outcome.started, outcome.session
        self.builds += int(outcome.built)
        if outcome.failure is None:
            self.warm_state = outcome.extra
        return outcome.summary, outcome.failure

    # ---- table ----
    def _computed(self, index, summary, snapshots):
        if self.inner:   # the points it leaves out are told; without any other it has no value
            sweep, across = summary['sweep'], summary['across_sweep']
            converged = len(across['left_out']) < len(sweep['values'])
            message = f"{len(across['left_out'])} of {len(sweep['values'])} points of its sweep left out" \
                if across['left_out'] else ''
            found = across['derived']
            if index in kept_run_indices(self.count):
                self.kept_sweeps.append({'run': index, **{name: sweep[name] for name in SWEEP_KEPT if name in sweep}})
        else:
            unconverged = run_convergence(summary)[1]
            converged, message, found = not unconverged, '; '.join(unconverged), summary['derived']
        if not converged:
            self.emit(LogEvent('warning', f'parameter study, run {index + 1}: {message}; its values are listed but '
                                          'used in no statistic'))
        self._append(index, _COMPLETED if converged else _NOT_CONVERGED, message, found, snapshots=snapshots)

    def _failed(self, index, failure):
        self.emit(LogEvent('error', lost_run_text('parameter study, run', index + 1, failure.message)))
        self.last_live, self.reused_session = False, None   # a failed run's state is not rerun
        self.failure = self.failure or failure
        self.out_of_memory = self.out_of_memory or failure.out_of_memory
        self.shortages.append(failure.memory_shortage)
        self._append(index, _FAILED, failure.message, {}, failure.memory_shortage)

    def _append(self, index, status, message, derived, shortage=None, snapshots=()):
        values = self.resolved.run_values(index)
        for key, entry in (('label', self.resolved.labels[index]), ('kind', self.resolved.kinds[index]),
                           ('status', status), ('message', message),
                           ('memory_shortage', _shortage_record(shortage))):
            self.table[key].append(entry)
        for name, value in values.items():
            self.table['parameters'][name].append(value)
        self.snapshots.append(self.kept_fields.take(snapshots) if snapshots and index in self.kept_runs else [])
        _append_derived_row(self.table, self.derived_names, self.reference_names, self.values,
                            parameter_set_spec(self.spec, values) if self.reference_names else self.spec, derived)

    def _add_costs(self, index, summary):
        """Keep what summed_runs adds up (not the whole summary: a study can have thousands of runs)."""
        kept = {name: summary.get(name) for name in ('ticks', 'study_seconds', 'results_seconds')}
        kept['time_check'] = summary.get('time_check') if len(self.runs) < _TIME_CHECKED_RUNS else None
        self.runs.append((f'run {index + 1}', kept))

    # ---- outcome ----
    def _finish(self, cancelled):
        """The last computed run's summary with the study's totals and report; None after StudyFailed."""
        summary, n_rows = self.summary, len(self.table['status'])
        if summary is None:
            message = ('the parameter study was cancelled before any run was computed' if cancelled else
                       f'no run of the parameter study could be computed; first error: {self.failure.message}')
            self.emit(StudyFailed(message, '' if cancelled or self.failure is None else self.failure.traceback,
                                  out_of_memory=self.out_of_memory, session_live=self.session is not None,
                                  memory_shortage=None if cancelled else worst_shortage(self.shortages)))
            return None
        if not self.last_live:
            _drop_live_results(summary, self.session, self.on_session, self.emit)
        summary.update(summed_runs(self.runs))
        summary['status'] = 'cancelled' if cancelled else 'completed'
        summary['sweep'], summary['sweep_index'] = None, None
        if self.inner:   # of the last run alone: the table and 'sweeps' have those of every run
            del summary['across_sweep']
        resolved = self.resolved
        report = {'method': resolved.method, 'seed': resolved.seed, 'names': list(resolved.names),
                  'nominal': dict(resolved.nominal), 'planned_runs': self.count - int(resolved.kinds[0] == 'nominal'),
                  'distributions': {name: {'distribution': marginal.distribution, 'spread': marginal.spread,
                                           'lower': _bound(marginal.lower), 'upper': _bound(marginal.upper)}
                                    for name, marginal in resolved.marginals.items()},
                  'correlations': resolved.correlations, 'builds': self.builds, 'run_index': self.run_index,
                  'kept_fields': [index for index, snapshots in enumerate(self.snapshots) if snapshots],
                  **study_report(resolved, self.table, n_rows < self.count), 'table': self.table}
        if self.inner:
            report['sweeps'] = self.kept_sweeps
        report['message'] = report_message(report)
        missed = missed_limits_text(report)
        if missed:
            self.emit(LogEvent('warning', f'parameter study: {missed}'))
        if report['kept_fields']:
            self.emit(LogEvent('info', f"parameter study: stored fields of {len(report['kept_fields'])} runs kept "
                                       f'({format_bytes(self.kept_fields.stored_bytes)})'))
        summary['parameter_study'], summary['run_snapshots'] = report, self.snapshots
        self.emit(LogEvent('info', f"parameter study: {report['message']}"))
        return summary

    def _run_emit(self, index):
        """emit of one run: Progress over the whole study, the run's own fraction as the stage fraction."""
        def emit(event):
            if isinstance(event, Progress):
                inner = _clamped_fraction(event)
                label = f'run {index + 1}/{self.count}'
                event = replace(event, fraction=min((index + inner) / self.count, 1.0),
                                wall_elapsed=run_clock() - self.wall_start,
                                message=f'{label}: {event.message}' if event.message else label, stages=(_STAGE,),
                                stage_index=0, stage_fraction=inner, stage_elapsed=event.wall_elapsed,
                                counted=(index, self.count, 'runs'))
            self.cases.emit(event)
        return emit


def _bound(value):
    """A cut for JSON: None when unbounded."""
    return float(value) if math.isfinite(value) else None
