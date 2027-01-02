"""selftest (built-in CPU cases, then the registered SelfTestCases and their variants) and selftest_examples (examples
with an analytic comparison): planning, cache reuse, run records (timing, VRAM, counts, time estimates), reports."""
import copy
import itertools
import math
import time
import traceback
import warnings
from pathlib import Path

from .. import __version__
from ..app_state.examples import circuit_files, model_files
from ..core import gpu_memory
from ..core.run_times import checked_level
from ..io.model_io import load_model
from ..io.results_io import NONFINITE_STRINGS, json_safe, read_json, write_json
from ..model.builder import ESTIMATE_FLOOR_BYTES, estimate_gap, estimate_verdict
from ..model.describe import REGENERATE_COMMAND, reference_files, same_reference, topic_failures
from ..model.describe_goals import EXAMPLES_DIR, START_EXAMPLES
from ..model.describe_search import lookup_problems
from ..model.estimates import estimate_model
from ..model.import_contracts import check as check_import_contracts, rule_text
from ..model.schema import TIME_DEPENDENT_STUDY, Issue, get_registry, solver_backend, solver_grid
from ..model.selftest_cache import CACHE_FILE, DependencyTrace, SelftestCache, call_trace, environment_key, file_hash
from ..model.selftest_examples import (ANALYTIC_REPORT_FILE, analytic_report, example_record, failed_example_record,
                                       has_analytic_comparison)
from ..model.spec import SolverSpec
from ..model.structure_index import CONVENTIONS_PATH, STRUCTURE_INDEX_PATH, structure_index_text
from ..model.validate import validate
from ..times_report import history_store
from ..times_report import records as times_records
from .common import API_REFERENCE_PATH, _as_spec, _error_text, _issue_record
from .photonic_circuits import check_circuit, load_circuit
from .run_pipeline import _LIVE_RESULTS_WARNING_PATTERN, _final_state_only, run

BUILTIN_SELFTESTS = ('examples_validate', 'api_reference_current', 'describe_topics',
                     'import_contracts', 'structure_index_current')   # CPU, run first (a named run: only those named)
# report subset -> report file in out_dir; a run of subset 'all' writes the 'light' and the 'heavy' file, then the
# examples run once (ANALYTIC_REPORT_FILE).
SELFTEST_REPORT_FILES = {'light': 'selftest_report_light.json', 'heavy': 'selftest_report_heavy.json',
                         'named': 'selftest_report_named.json'}
CHECK_KEYS = ('measured', 'expected', 'error', 'tolerance', 'details')     # SelfTestCase.check() result
_MAX_LINE_CHARS = 200                  # structure_index_current: quoted line length; text of one failed check
_MAX_NAMED_CHECKS = 5                  # failed checks a case message names (all: the record's details)


# ---- selftest ----
class _SelftestPlan:
    """The tests of one selftest call in run order, for its progress events: 'begin' per phase (n_run, n_reused),
    'start' per test (1-based index over every phase, last_wall_time, remaining = the summed last run times of it and
    every later test, n_untimed of those never timed, time_estimate of its runs or None), then its finished record
    (with 'time_estimate': before / n_checked_runs / split); a raising callback is dropped."""

    def __init__(self, progress, cache):
        self.callback = progress
        self.cache = cache
        self.phases = []     # (label, n_run, n_reused)
        self.items = []      # (section, key, name, last seconds or None) of every phase in run order
        self.index = 0
        self.failure = None  # warning text of a dropped callback, taken by the phase that saw it

    def add_phase(self, label, tests, n_reused):
        """Plan a phase of tests [(cache section, key, name)] in run order -> its phase number."""
        self.phases.append((label, len(tests), n_reused))
        for section, key, name in tests:
            last = None if self.cache is None else self.cache.last_wall_time(section, key)
            self.items.append((section, key, name, last))
        return len(self.phases) - 1

    def begin(self, phase):
        label, n_run, n_reused = self.phases[phase]
        self.emit({'event': 'begin', 'phase': label, 'n_run': n_run, 'n_reused': n_reused,
                   'n_total': len(self.items)})

    def start(self, time_estimate=None):
        """'start' event of the next planned test (time_estimate: _specs_time_estimate of its runs)."""
        later = [item[3] for item in self.items[self.index:]]
        name, last = self.items[self.index][2:]
        self.index += 1
        self.emit({'event': 'start', 'index': self.index, 'n_total': len(self.items), 'name': name,
                   'last_wall_time': last, 'remaining': sum(seconds for seconds in later if seconds is not None),
                   'n_untimed': sum(1 for seconds in later if seconds is None), 'time_estimate': time_estimate})

    def finish(self, seconds, event):
        """Keep the started test's run time for later estimates, then emit its record (or 'skipped' event)."""
        section, key = self.items[self.index - 1][:2]
        if self.cache is not None:
            self.cache.record_wall_time(section, key, seconds)
        self.emit(event)

    def emit(self, event):
        if self.callback is None:
            return
        try:
            self.callback(event)
        except Exception as exc:   # e.g. a closed stdout pipe: must not end the selftest (as _Collector.emit)
            self.callback = None
            self.failure = f'progress callback failed: {_error_text(exc)}; progress disabled'

    def take_warnings(self):
        failure, self.failure = self.failure, None
        return [] if failure is None else [failure]


@history_store.paused()
def selftest(out_dir=None, names=None, progress=None, heavy=False, reset=False, timing='basic',
             all_examples=False) -> dict:
    """Built-in CPU cases, then the registered cases, never timed first, then by last wall time (names: only those,
    built-ins included only when named; else every built-in and by heavy: False light, True heavy, None all, which
    then also runs the selftest_examples run) -> report dict; out_dir -> the subset's
    report files + run directories (also partial on an interrupt) + CACHE_FILE: an unnamed case that passed with
    unchanged dependencies is reused, not rerun (reset True: rerun all) + the times of every run
    (times_report.records.FILE_NAME; without out_dir under 'times' in the run records); progress(event): 'begin' per
    phase, 'start' per test, then its case or example record (_SelftestPlan). timing: as api.run. all_examples (heavy
    None only): then also the examples without a reference, for their times. Estimates price on an out-of-date stored machine profile
    too (marked outdated); only the time_profile_current case checks it."""
    registry = get_registry()
    timing = checked_level(timing)
    builtin_names, cases, subset = _selected_cases(registry, names, heavy)
    if all_examples and subset != 'all':
        raise ValueError('all_examples goes with the run of everything (heavy=None) or with selftest_examples')
    n_skipped = len(registry.selftests()) - len(cases)
    out_dir = None if out_dir is None else Path(out_dir)
    start = time.perf_counter()
    records, warnings, reused = [], [], []
    all_cases_ran = False
    available_backends = _available_backends()
    cache = _selftest_cache(out_dir, available_backends)
    cases = _untimed_then_fastest(cases, cache, 'cases', lambda case: case.name)
    reuse = cache is not None and not reset and subset != 'named'
    reusable = {}   # case name -> its reused record
    for case in cases if reuse else ():
        record = cache.reusable_record('cases', case.name)
        if record is not None:
            reusable[case.name] = record
    builtins = tuple((name, run_builtin) for name, run_builtin in zip(
        BUILTIN_SELFTESTS, (_examples_validate_case, _api_reference_case, _describe_topics_case,
                            _import_contracts_case, _structure_index_case), strict=True)
                      if name in builtin_names)
    plan = _SelftestPlan(progress, cache)
    phase = plan.add_phase(f'{subset} cases', [('cases', name, name) for name, _ in builtins]
                           + [('cases', case.name, case.name) for case in cases if case.name not in reusable],
                           len(reusable))
    examples_plan = (_plan_examples(None, cache, cache is not None and not reset, plan, all_examples)
                     if subset == 'all' else None)
    times_log = _times_log(out_dir, subset, timing, available_backends, cache)
    skipped_backend = []   # cases that cannot be judged here: every run, or one their check reads, needs a GPU
    interrupt = None   # the KeyboardInterrupt in flight: gets the partial report as .partial_report (CLI counts)
    plan.begin(phase)
    try:
        for _, run_builtin in builtins:
            plan.start()
            record = run_builtin(registry)
            records.append(record)
            plan.finish(record['wall_time'], record)
        for case in cases:
            if case.name in reusable:
                reused.append(case.name)
                records.append(reusable[case.name])
                continue
            before = _specs_time_estimate(_case_estimate_specs(case, available_backends, registry), registry,
                                          save_arrays=out_dir is not None)
            plan.start(before)
            case_start = time.perf_counter()
            from ..fem.gmsh3d import default_disk_cache_off   # entered before the trace: no gmsh disk hit hides code
            with default_disk_cache_off(), DependencyTrace() as trace:
                record = _registered_case(case, out_dir, available_backends, registry, timing)
            if record is not None:
                case_runs = _case_runs(record)
                _keep_history(case_runs, lambda variant, run_name, spec: history_store.selftest_origin(
                    case.name, run_name, spec, variant is None), warnings)
                if times_log is not None:
                    times_log.add(times_records.SELFTEST, case.name, record, case_runs)
                run_records = [*record['runs'].values(), *(run for variant in (record.get('variants') or {}).values()
                                                           for run in variant['runs'].values())]
                record['time_estimate'] = _time_estimate_after(before, run_records, record['wall_time'])
                _fail_on_broken_recipe(record, before)
                _set_worst_deviations(record, run_records)
            if record is None:
                skipped_backend.append(case.name)
                plan.finish(time.perf_counter() - case_start,
                            {'event': 'skipped', 'name': case.name,
                             'message': 'needs the gpu backend (cupy and a CUDA device), not usable here'})
                continue
            if cache is not None:
                cache.store('cases', case.name, record, trace.units())
            records.append(record)
            plan.finish(record['wall_time'], record)
        all_cases_ran = True
    except KeyboardInterrupt as exc:
        interrupt = exc
        raise
    finally:   # an interrupt (KeyboardInterrupt) still writes the cases already run
        warnings.extend(plan.take_warnings())
        if cache is not None:
            cache.write()
        if not all_cases_ran:
            warnings.append(f'selftest interrupted after {len(records)} cases; the report is partial')
        if skipped_backend:
            warnings.append(f'{len(skipped_backend)} cases skipped: they need the gpu backend (cupy and a CUDA '
                            f'device), not usable here')
        variants_only = [record['name'] for record in records if record.get('variants_only')]
        if variants_only:
            warnings.append(f"{len(variants_only)} cases judged by their variants only (their own gpu runs skipped): "
                            f"{', '.join(variants_only)}")
        counts = _case_counts(records)
        report = {'open_sol_version': __version__, 'passed': all_cases_ran and counts['n_passed'] == len(records),
                  'n_cases': len(records), **counts, 'subset': subset, 'n_skipped': n_skipped + len(skipped_backend),
                  'skipped_backend': skipped_backend, 'n_reused': len(reused), 'reused': reused,
                  'backends': list(available_backends),
                  'wall_time': time.perf_counter() - start, 'device': _device_record(), 'warnings': warnings,
                  'cases': records}
        if times_log is not None and (examples_plan is None or not all_cases_ran):
            warnings.extend(times_log.end(reused, all_cases_ran))
        report['times_file'] = None if times_log is None else str(times_log.path)
        report['report_files'] = ([] if out_dir is None
                                  else _write_selftest_reports(out_dir, report, registry, all_cases_ran))
        if interrupt is not None:
            interrupt.partial_report = report
    if examples_plan is not None:   # everything: then the examples (the case reports are already written)
        _add_example_run(report, out_dir, plan, examples_plan, cache, times_log, timing, reused)
    return report


def _times_log(out_dir, subset, timing, available_backends, cache):
    """The writer of the times file of one call; None without out_dir."""
    if out_dir is None:
        return None
    return times_records.TimesLog(out_dir, subset, timing, 'gpu' in available_backends,
                                  {**cache.environment, 'call_trace': call_trace()})


def _keep_history(runs, origin_of, warnings):
    """Add the timed runs [(variant or None, run name, model file, run record)] of a test to the run history of this
    machine and take what only it needs out of their records; origin_of(variant, run name, spec) -> Origin. What fails is
    told once at the end."""
    for variant, run_name, _model, entry in runs:
        kept = entry.pop('history', None)
        if kept is None or not entry.get('times'):
            continue
        try:
            history_store.add_record(origin_of(variant, run_name, kept['spec']), entry['times'], entry.get('run_status')
                                     or entry['status'], 'selftest', kept['machine'], kept['versions'])
        except Exception as exc:   # no reason to end a self-test of hours
            text = f'runs are missing in the run history: {_error_text(exc)}'
            if text not in warnings:
                warnings.append(text)


def _case_runs(record):
    """[(variant or None, run name, model file or None, run record)] of a case record."""
    runs = [(None, record['runs']), *((name, variant['runs']) for name, variant in (record.get('variants') or {}).items())]
    return [(variant, run_name, None if entry.get('out_dir') is None else str(Path(entry['out_dir']) / 'model.json'),
             entry) for variant, entries in runs for run_name, entry in entries.items()]


def _selftest_cache(out_dir, available_backends):
    """SelftestCache of out_dir/CACHE_FILE for this machine's environment; None without out_dir."""
    if out_dir is None:
        return None
    device = _device_record()
    return SelftestCache(out_dir / CACHE_FILE, environment_key(available_backends, device and device['name']))


def _add_example_run(report, out_dir, plan, examples_plan, cache, times_log, timing, reused_cases):
    """selftest all mode: the planned examples run once -> report 'examples' (its counts), its report file appended;
    passed only when the examples run passed too."""
    count_keys = ('passed', 'n_examples', 'n_passed', 'n_failed', 'n_error', 'n_no_tolerance', 'n_no_reference',
                  'n_skipped_backend', 'n_reused', 'wall_time', 'warnings')
    try:
        examples_report = _run_examples(out_dir, examples_plan, plan, cache, time.perf_counter(), times_log, timing,
                                        reused_cases)
    except KeyboardInterrupt as interrupt:   # the CLI prints the case counts and the partial examples counts
        examples_report = interrupt.partial_report
        report['examples'] = {key: examples_report[key] for key in count_keys}
        report['report_files'] = report['report_files'] + examples_report['report_files']
        report['passed'] = False
        interrupt.partial_report = report
        raise
    report['examples'] = {key: examples_report[key] for key in count_keys}
    report['report_files'] = report['report_files'] + examples_report['report_files']
    report['passed'] = report['passed'] and examples_report['passed']


def _write_selftest_reports(out_dir, report, registry, all_cases_ran):
    """Write the report to its subset's file ('all' -> the light and the heavy file, each with the built-ins, its own
    cases and counts) -> the written file names."""
    if report['subset'] != 'all':
        name = SELFTEST_REPORT_FILES[report['subset']]
        _write_report_keeping_timings(out_dir / name, report)
        return [name]
    heavy_names = {case.name for case in registry.selftests() if case.heavy}
    names = []
    for subset, keep_heavy in (('light', False), ('heavy', True)):
        records = [record for record in report['cases']
                   if record['name'] in BUILTIN_SELFTESTS or (record['name'] in heavy_names) == keep_heavy]
        counts = _case_counts(records)
        n_registered = sum(1 for case in registry.selftests() if case.heavy == keep_heavy)
        skipped_backend = [name for name in report['skipped_backend'] if (name in heavy_names) == keep_heavy]
        reused = [name for name in report['reused'] if (name in heavy_names) == keep_heavy]
        part = dict(report, subset=subset, cases=records, n_cases=len(records), **counts,
                    passed=all_cases_ran and counts['n_passed'] == len(records),
                    n_skipped=len(registry.selftests()) - n_registered + len(skipped_backend),
                    skipped_backend=skipped_backend, n_reused=len(reused), reused=reused)
        names.append(SELFTEST_REPORT_FILES[subset])
        _write_report_keeping_timings(out_dir / names[-1], part)
    return names


def _write_report_keeping_timings(path, report):
    """Write a selftest / examples report; an existing one first leaves its timing summary in <stem>_prev.json."""
    if path.exists():
        try:
            previous_timings = _report_timings(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:   # an unreadable old report never stops the write
            previous_timings = {'source': path.name, 'error': f'{type(exc).__name__}: {exc}'}
        write_json(path.with_name(f'{path.stem}_prev.json'), previous_timings)
    write_json(path, report)


def _report_timings(path):
    """Timing summary of a report file: file time, version, subset, counts, wall_time, device and per case (or
    example) {status, wall_time, reused}."""
    old_report = read_json(path)
    reused_names = set(old_report.get('reused') or [])
    records = old_report['cases'] if 'cases' in old_report else old_report.get('examples', [])
    case_timings = {}
    for record in records:
        name = record.get('name', record.get('example'))
        case_timings[name] = {'status': record.get('status'), 'wall_time': record.get('wall_time'),
                              'reused': name in reused_names}
    summary_keys = ('open_sol_version', 'subset', 'passed', 'n_cases', 'n_examples', 'n_passed',
                    'n_failed', 'n_error', 'n_reused', 'wall_time', 'device')
    file_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(path.stat().st_mtime))
    return {'source': path.name, 'written': file_time, **{key: old_report[key] for key in summary_keys
                                                          if key in old_report}, 'cases': case_timings}


def _untimed_then_fastest(items, cache, section, key_of):
    """items in run order: never timed first, then by the cache's last wall time (ties keep the given order); no
    cache: as given."""
    if cache is None:
        return list(items)
    seconds = [cache.last_wall_time(section, key_of(item)) for item in items]
    order = sorted(range(len(items)), key=lambda index: (seconds[index] is not None, seconds[index] or 0.0))
    return [items[index] for index in order]


def _case_counts(records):
    """{n_passed, n_failed, n_error} of selftest case records by status (as the analytic report counts)."""
    statuses = [record['status'] for record in records]
    return {'n_passed': statuses.count('passed'), 'n_failed': statuses.count('failed'),
            'n_error': len(statuses) - statuses.count('passed') - statuses.count('failed')}


def _selected_cases(registry, names, heavy):
    """(built-in names to run, registered SelfTestCases in registration order, report subset): only the named ones
    ('named'), else every built-in and heavy False / True / None -> 'light' / 'heavy' / 'all'; KeyError for unknown."""
    cases = registry.selftests()
    if names is None:
        if heavy is None:
            return BUILTIN_SELFTESTS, cases, 'all'
        if not isinstance(heavy, bool):
            raise TypeError(f'heavy must be False, True or None, got {heavy!r}')
        return BUILTIN_SELFTESTS, [case for case in cases if case.heavy == heavy], 'heavy' if heavy else 'light'
    names = [names] if isinstance(names, str) else list(names)
    registered = [case.name for case in cases]
    unknown = [name for name in names if name not in registered and name not in BUILTIN_SELFTESTS]
    if unknown:
        import difflib
        known = [*BUILTIN_SELFTESTS, *registered]
        guesses = []
        for name in unknown:
            close = difflib.get_close_matches(str(name), known, n=3)
            guesses.append(f"{name}" + (f" (did you mean {', '.join(close)}?)" if close else ''))
        others = '; the other names are known' if len(unknown) < len(names) else ''
        raise KeyError(f"unknown selftest {', '.join(guesses)}{others} (selftest --list lists all)")
    return ([name for name in BUILTIN_SELFTESTS if name in names], [case for case in cases if case.name in names],
            'named')


def case_record(name, label, description):
    """Selftest report case entry before it ran (status 'error' until set)."""
    return {'name': name, 'label': label, 'description': description, 'status': 'error', 'measured': None,
            'expected': None, 'error': None, 'tolerance': None, 'details': {}, 'message': '', 'wall_time': 0.0,
            'runs': {}}


def set_outcome(record, measured, expected, error, tolerance, details):
    """Fill a case record from a comparison (values made JSON-able: a TypeError here makes the case an 'error');
    passed when the error is finite and <= tolerance; the message of a failed one names the failed checks."""
    passed = math.isfinite(error) and error <= tolerance
    details = json_safe(details)
    record.update(status='passed' if passed else 'failed', measured=json_safe(measured),
                  expected=json_safe(expected), error=error, tolerance=tolerance, details=details,
                  message='' if passed else (f'error {error:.4g} is not <= tolerance {tolerance:.2g}'
                                             + _failed_checks_text(details, error, tolerance)))


def _failed_checks_text(details, error, tolerance):
    """': <check> (<value against limit>); ...' of a failed comparison, from the details the selftest helpers record:
    the 'failed' / 'failed_checks' list with its 'checks' entries, else the 'errors' above the tolerance (only where
    the case error is the largest of them), else the 'worst_item' / 'worst' name; '' when they name nothing."""
    if not isinstance(details, dict):
        return ''
    failed = details.get('failed') or details.get('failed_checks')
    errors = details.get('errors')
    if isinstance(failed, (list, dict)):
        checks = details.get('checks')
        texts = [f"{name}{_check_numbers_text(checks.get(name) if isinstance(checks, dict) else None)}"
                 for name in map(str, failed)]
    elif (isinstance(errors, dict) and errors
          and all(isinstance(value, float) or value in NONFINITE_STRINGS.values() for value in errors.values())
          and (not math.isfinite(error) or max(map(float, errors.values())) == error)):
        above = [(name, float(value)) for name, value in errors.items() if not float(value) <= tolerance]
        above.sort(key=lambda item: -item[1] if math.isfinite(item[1]) else -math.inf)
        texts = [f'{name} (error {value:.3g})' for name, value in above]
    else:
        worst = details.get('worst_item', details.get('worst'))
        texts = [f'worst: {worst}'] if isinstance(worst, str) else []
    if not texts:
        return ''
    n_more = len(texts) - _MAX_NAMED_CHECKS
    more = f'; and {n_more} more (details in the report)' if n_more > 0 else ''
    return ': ' + '; '.join(text[:_MAX_LINE_CHARS] for text in texts[:_MAX_NAMED_CHECKS]) + more


def _check_numbers_text(entry):
    """' (error 3.15e-07, limit 1e-07)' of one failed sub-check ({'passed': False, ...}: the keys SubChecks writes), its
    value or message where it has no limit, '' for a bare flag."""
    if not isinstance(entry, dict):
        return ''
    parts = [f'{label} {value:.3g}' if isinstance(value, float) else f'{label} {value}'
             for key, label in (('error', 'error'), ('value', 'value'), ('expected', 'expected'),
                                ('tolerance', 'limit'), ('upper_bound', 'at most'), ('lower_bound', 'at least'))
             if (value := entry.get(key)) is not None]
    return f" ({', '.join(parts or [str(entry['message'])])})" if parts or entry.get('message') else ''


def set_error(record, exc):
    """Mark a case record 'error' (call inside the except block: it formats the current traceback)."""
    record.update(status='error', message=_error_text(exc), details={'traceback': traceback.format_exc()})


def _builtin_case(name, label, description):
    """Decorator of a built-in case body(registry, record) -> run(registry) returning its record: a fresh case_record,
    wall_time set."""
    def decorate(body):
        def run_case(registry):
            start = time.perf_counter()
            record = case_record(name, label, description)
            try:
                body(registry, record)
            except Exception as exc:   # an 'error' case (describe's doc-check RuntimeError too); the others still run
                set_error(record, exc)
            record['wall_time'] = time.perf_counter() - start
            return record
        return run_case
    return decorate


@_builtin_case('examples_validate', 'Examples validate',
               'Every model file under examples/ (GUI Examples menu) loads and validates without errors, every '
               'photonic circuit file there passes its own check (with its variation) '
               '(CPU), and the files of its Start here group are there; an error only from an optional package / '
               'program missing on this machine (gmsh, nvmath-python, ...) is listed as not checked, not counted. '
               'error = number of failing files (1 without the examples folder), tolerance 0.')
def _examples_validate_case(registry, record):
    """Built-in case: every examples/**/*.json loads and validates without errors, and every START_EXAMPLES file is
    there; files whose only errors are Issue.missing_package ones go to 'not_checked'. It fails where there is no
    example to check: it is the check of an installation (INSTALL.md)."""
    details, not_checked = {}, {}
    model_paths = model_files()
    if not model_paths:
        set_outcome(record, 1, 0, 1.0, 0.0, {'n_files': 0, 'folder': str(EXAMPLES_DIR)})
        record['message'] = (f'no example models in {EXAMPLES_DIR}: nothing was checked. The examples come with a '
                             'checkout of the repository (pip install -e .), not with an installed package')
        return
    for name in START_EXAMPLES:
        if EXAMPLES_DIR / f'{name}.json' not in model_paths:
            missing = Issue('error', ('model',), 'named in model.describe_goals.START_EXAMPLES, but no such file')
            details[f'{name}.json'] = [_issue_record(missing)]
    for path in model_paths:
        relative_path = path.relative_to(EXAMPLES_DIR).as_posix()
        try:
            issues = validate(load_model(path), registry)
        except Exception as exc:   # a file that fails to load is a failing example, not a selftest crash
            issues = [Issue('error', ('model',), f'loading failed: {_error_text(exc)}')]
        errors = [issue for issue in issues if issue.level == 'error']
        if errors and all(issue.missing_package for issue in errors):
            not_checked[relative_path] = sorted({issue.missing_package for issue in errors})
        elif errors:
            details[relative_path] = [_issue_record(issue) for issue in errors]
    circuit_paths = circuit_files()
    for path in circuit_paths:
        try:
            circuit = load_circuit(path)
            errors = [issue for issue in check_circuit(circuit, with_variation=circuit.variation is not None)['issues']
                      if issue['level'] == 'error']
        except Exception as exc:
            errors = [_issue_record(Issue('error', ('circuit',), f'loading failed: {_error_text(exc)}'))]
        if errors:
            details[path.relative_to(EXAMPLES_DIR).as_posix()] = errors
    set_outcome(record, len(details), 0, float(len(details)), 0.0,
                {'n_files': len(model_paths), 'n_circuit_files': len(circuit_paths), 'failing': details,
                 'not_checked': not_checked})
    messages = []
    if details:
        messages.append(f"examples with load or validation errors: {', '.join(details)}")
    if not_checked:
        missing = sorted({name for names in not_checked.values() for name in names})
        messages.append(f"{len(not_checked)} examples not fully checked: {', '.join(missing)} missing on this "
                        'machine')
    if messages:
        record['message'] = '; '.join(messages)


@_builtin_case('api_reference_current', 'API reference current',
               'The full reference passes its documentation checks (a missing or extra help '
               'text, a character outside ASCII), and describe finds a few names, misspelt names and words. A copy '
               'written into the package folder (describe --update-reference) that is out of date is named, no error. '
               'error = number of look-ups that miss, tolerance 0.')
def _api_reference_case(registry, record):
    """Built-in case: describe's reference_files() can be made (its documentation checks raise), and
    model.describe_search finds what it should; written copies of the files that differ go to 'out_of_date'."""
    lookups = lookup_problems(registry)
    folder = API_REFERENCE_PATH.parent
    out_of_date = [name for name, text in reference_files(registry).items() if (folder / name).is_file()
                   and not same_reference((folder / name).read_text(encoding='utf-8'), text)]
    set_outcome(record, len(lookups), 0, float(len(lookups)), 0.0, {'lookups': lookups, 'out_of_date': out_of_date})
    note = [f"the written copies {' and '.join(out_of_date)} are out of date: {REGENERATE_COMMAND}, or delete them"
            ] if out_of_date else []
    if lookups or note:
        record['message'] = '; '.join([*lookups, *note])


@_builtin_case('describe_topics', 'Describe topics',
               'describe answers every topic it lists (model sections, physics types and features, couplings, '
               'studies, results, selftests). error = number of failing topics, tolerance 0.')
def _describe_topics_case(registry, record):
    """Built-in case: model.describe.topic_failures is empty."""
    failures = topic_failures(registry)
    set_outcome(record, len(failures), 0, float(len(failures)), 0.0, {'failing': failures})
    if failures:
        first = next(iter(failures))
        record['message'] = f'{len(failures)} describe topics fail, first {first}: {failures[first]}'


@_builtin_case('import_contracts', 'Import contracts',
               'Every import of the package keeps the layering / lazy-import rules of '
               'model/import_contracts.py, and no rule there is stale (an importer pattern matching no '
               'module, an exception no import uses). error = violations + stale rules, tolerance 0.')
def _import_contracts_case(registry, record):
    """Built-in case: every package import keeps the import contracts of model.import_contracts (AST scan, CPU)."""
    report = check_import_contracts()
    n_violations = sum(len(found) for found in report['violations'].values())
    n_problems = n_violations + len(report['stale'])
    set_outcome(record, n_problems, 0, float(n_problems), 0.0, report)
    messages = [f"{name} ({rule_text(name)}): {'; '.join(found[:3])}{' ...' if len(found) > 3 else ''}"
                for name, found in report['violations'].items()]
    messages += [f'stale rule {text}' for text in report['stale']]
    if messages:
        record['message'] = ' | '.join(messages)


@_builtin_case('structure_index_current', 'Structure index current',
               f'{STRUCTURE_INDEX_PATH.name} (the module index agents read) equals the text generated from '
               'the module docstrings. error = number of differing lines, tolerance 0.')
def _structure_index_case(registry, record):
    """Built-in case: structure_index.md equals the text generated from the module docstrings (passes outside a
    repository checkout)."""
    if not CONVENTIONS_PATH.is_file():   # an installed package: no repository documents to keep current
        set_outcome(record, 0, 0, 0.0, 0.0, {'note': 'not a repository checkout'})
        return
    saved = (_normalized_lines(STRUCTURE_INDEX_PATH.read_text(encoding='utf-8'))
             if STRUCTURE_INDEX_PATH.is_file() else [])
    n_differing, first = _first_difference(saved, _normalized_lines(structure_index_text()))
    details = {'path': str(STRUCTURE_INDEX_PATH), 'n_differing': n_differing, **first}
    set_outcome(record, n_differing, 0, float(n_differing), 0.0, details)
    if n_differing:
        record['message'] = (f"{STRUCTURE_INDEX_PATH.name} differs from the generated text at line "
                             f"{details['first_line']}; regenerate it with: python -m open_sol describe --update-index")


def _first_difference(saved_lines, generated_lines):
    """(number of differing lines, {first_line (1-based), file_line, generated_line (clipped)} of the first one or {})
    of two _normalized_lines lists."""
    pairs = list(itertools.zip_longest(saved_lines, generated_lines))
    differing = [index for index, (saved_line, generated_line) in enumerate(pairs) if saved_line != generated_line]
    if not differing:
        return 0, {}
    file_line, generated_line = (_clipped_line(line) for line in pairs[differing[0]])
    return len(differing), {'first_line': differing[0] + 1, 'file_line': file_line, 'generated_line': generated_line}


def _normalized_lines(text):
    return text.replace('\r\n', '\n').rstrip('\n').split('\n')


def _clipped_line(line):
    return '<no line>' if line is None else line[:_MAX_LINE_CHARS]


def _available_backends():
    """('cpu', 'gpu') with a usable GPU (cupy and a CUDA device: one cached driver query), else ('cpu',)."""
    from ..core.backend import gpu_available
    return ('cpu', 'gpu') if gpu_available() else ('cpu',)


def _selftest_run_backend(spec):
    """'cpu' for a selftest spec on solver_defaults.backend 'cpu', else 'gpu' (an 'auto' case spec is a GPU run)."""
    return 'cpu' if spec.solver_defaults.backend == 'cpu' else 'gpu'


class _SkippedRunRead(KeyError):
    """A check read the result of a run that was skipped: the case cannot be judged on this machine."""


class _RunResults(dict):
    """{run name: Results} for check(): results_by_name[name] of a skipped run raises _SkippedRunRead (`in`, get and
    iteration see the run as absent: a check that copes with missing runs is judged); any other name a KeyError."""

    def __init__(self):
        super().__init__()
        self.skipped = set()

    def __missing__(self, run_name):
        raise (_SkippedRunRead if run_name in self.skipped else KeyError)(run_name)


def _registered_case(case, out_dir, available_backends=('cpu', 'gpu'), registry=None, timing='basic'):
    """Run every spec of a registered SelfTestCase through run(), then its check(), then its variants. Runs on a
    backend not in available_backends are skipped (check gets the rest); a case whose own runs all are skipped, or
    whose check reads a skipped one, is judged by its variants that ran (record 'variants_only'); None when nothing of
    it can be judged here."""
    start = time.perf_counter()
    record = case_record(case.name, case.label, case.description)
    own_runs_skipped = False
    try:
        specs = case.specs()
        case_backends = case.backends or (tuple(dict.fromkeys(_selftest_run_backend(spec) for spec in specs.values()))
                                          or ('cpu',))
        own_runs_skipped = not set(case_backends) & set(available_backends)
        if own_runs_skipped:
            record['runs'] = {run_name: _skipped_gpu_run() for run_name in specs}
        else:
            _run_and_check(case, specs, None if out_dir is None else out_dir / case.name, available_backends, record,
                           timing=timing)
    except _SkippedRunRead:
        own_runs_skipped = True
    except Exception as exc:   # a broken case is reported as 'error'; the other cases still run
        set_error(record, exc)
    if own_runs_skipped and not case.variants:
        return None
    if case.variants:
        registry = get_registry() if registry is None else registry
        record['variants'] = {variant.name: _variant_record(case, variant, out_dir, available_backends, registry, timing)
                              for variant in case.variants}
        statuses = {name: variant['status'] for name, variant in record['variants'].items()}
        if own_runs_skipped and not _judge_by_variants(record, statuses):
            return None
        worst = 'error' if 'error' in statuses.values() else 'failed' if 'failed' in statuses.values() else None
        if worst is not None and record['status'] == 'passed':
            record.update(status=worst, message='variants not passed: ' + ', '.join(
                f"{name} ({status}: {record['variants'][name]['message']})" for name, status in statuses.items()
                if status in ('failed', 'error')))
    record['wall_time'] = time.perf_counter() - start
    return record


def _skipped_gpu_run():
    """Run record of a selftest run skipped for want of a usable GPU."""
    return {'status': 'skipped', 'wall_time': 0.0, 'out_dir': None, 'timing': None, 'vram': None, 'counts': None,
            'message': 'gpu run skipped: no usable GPU (cupy and a CUDA device)'}


def _judge_by_variants(record, statuses):
    """Case record whose own (gpu) runs were skipped: take the outcome of its first ran variant that did not pass (else
    its first ran one) -> False when no variant ran either."""
    ran = [name for name, status in statuses.items() if status != 'skipped']
    if not ran:
        return False
    shown = next((name for name in ran if statuses[name] != 'passed'), ran[0])
    variant = record['variants'][shown]
    record.update({key: variant[key] for key in ('status', 'measured', 'expected', 'error', 'tolerance', 'details')},
                  variants_only=True,
                  message=f"own gpu runs skipped (no usable GPU): judged by the variants {', '.join(ran)}; "
                          f"comparison of '{shown}'" + (f": {variant['message']}" if variant['message'] else ''))
    return True


def _run_and_check(case, specs, case_dir, available_backends, record, tolerance=None, timing='basic'):
    """Run specs (skipping runs off available_backends), then case.check() into record (tolerance None = the
    check's own); the Results are closed afterwards, also on a raise (_SkippedRunRead: the check reads a skipped
    run)."""
    results_by_name = _RunResults()
    try:
        for run_name, spec in specs.items():
            if _selftest_run_backend(spec) not in available_backends:
                results_by_name.skipped.add(run_name)
                record['runs'][run_name] = _skipped_gpu_run()
                continue
            run_dir = None if case_dir is None else case_dir / run_name
            results, run_record = _selftest_run(spec, run_dir, case.max_wall_time, timing=timing)
            record['runs'][run_name] = run_record
            if results is not None:
                results_by_name[run_name] = results
            if run_record['status'] != 'completed':
                record.update(status='failed', message=f"run '{run_name}' ended with status "
                                                       f"'{run_record['status']}': {run_record['message']}")
                return
        outcome = case.check(results_by_name)
        missing = [key for key in CHECK_KEYS if key not in outcome]
        if missing:
            raise ValueError(f"check() of '{case.name}' returned no {', '.join(missing)}")
        set_outcome(record, outcome['measured'], outcome['expected'], float(outcome['error']),
                     float(outcome['tolerance'] if tolerance is None else tolerance), outcome['details'])
    finally:
        for results in results_by_name.values():
            results._close(copy_to_host=False)   # nothing is read after the check (the run directories hold the rest)


def _variant_record(case, variant, out_dir, available_backends, registry, timing='basic'):
    """Report entry of one SelfTestVariant: the case's runs moved by _variant_spec, judged by its own tolerance."""
    start = time.perf_counter()
    record = {'status': 'error', 'backend': variant.backend, 'precision': variant.precision, 'measured': None,
              'expected': None, 'error': None, 'tolerance': variant.tolerance, 'details': {}, 'message': '',
              'wall_time': 0.0, 'runs': {}}
    try:
        specs = variant_specs(case, variant, registry)
        if not specs:
            raise ValueError(f"variant '{variant.name}' of '{case.name}': the case has no runs to repeat")
        if not {_selftest_run_backend(spec) for spec in specs.values()} & set(available_backends):
            record.update(status='skipped', message='gpu variant skipped: no usable GPU (cupy and a CUDA device)')
        else:
            case_dir = None if out_dir is None else out_dir / case.name / f'variant_{variant.name}'
            _run_and_check(case, specs, case_dir, available_backends, record, variant.tolerance, timing)
    except _SkippedRunRead:
        record.update(status='skipped', message='gpu variant skipped: no usable GPU (cupy and a CUDA device)')
    except Exception as exc:   # reported as an 'error' variant; the case's other variants still run
        set_error(record, exc)
    record['wall_time'] = time.perf_counter() - start
    return record


def variant_specs(case, variant, registry):
    """{run name: spec moved by _variant_spec} of the case's runs a variant repeats (variant.runs, () = all, in specs()
    order); ValueError naming a variant run specs() lacks."""
    specs = case.specs()
    unknown = [name for name in variant.runs if name not in specs]
    if unknown:
        raise ValueError(f"variant '{variant.name}' of '{case.name}' names runs {unknown} the case does not have "
                         f"(has: {', '.join(specs)})")
    return {run_name: _variant_spec(spec, variant, registry) for run_name, spec in specs.items()
            if not variant.runs or run_name in variant.runs}


def _variant_spec(spec, variant, registry):
    """Copy of a selftest spec on the variant's backend; with a precision, every role it applies to gets its own
    solver node (the assigned node's or the Automatic type and settings, precision replaced; orphaned nodes dropped)."""
    spec = copy.deepcopy(spec)
    if variant.backend is not None:
        spec.solver_defaults.backend = variant.backend
    if variant.precision is None:
        return spec
    backend = solver_backend(spec)
    nodes = {node.name: node for node in spec.solvers}
    replaced = set()
    for physics_spec in spec.physics:
        for role, solver_role in registry.physics_type(physics_spec.type).solver_roles.items():
            if not solver_role.used_in(spec.study.type) or (variant.roles and role not in variant.roles):
                continue
            node = nodes.get(physics_spec.solvers.get(role))
            type_name, settings = ((node.type, dict(node.settings)) if node is not None
                                   else solver_role.automatic(backend, solver_grid(spec, physics_spec),
                                                              spec.study.type))
            solver_type = registry.solver_type(type_name)
            if not any(param.name == 'precision' for param in solver_type.params):
                if variant.roles and variant.precision not in solver_type.precisions:
                    raise ValueError(f"variant '{variant.name}': the {role} solver of physics '{physics_spec.name}' "
                                     f"({type_name}) has no precision {variant.precision!r}")
                continue
            node_name = f'{variant.name}_{physics_spec.name}_{role}'
            if node_name in nodes:
                raise ValueError(f"variant '{variant.name}': the case already has a solver node '{node_name}' (the "
                                 'variant node pattern <variant>_<physics>_<role>): rename that node')
            spec.solvers.append(SolverSpec(node_name, type_name, dict(settings, precision=variant.precision)))
            if node is not None:
                replaced.add(node.name)
            physics_spec.solvers[role] = node_name
    still_used = {name for physics_spec in spec.physics for name in physics_spec.solvers.values()}
    spec.solvers = [node for node in spec.solvers if node.name not in replaced - still_used]
    return spec


def _selftest_run(spec, run_dir, max_wall_time, timing='basic'):
    """(Results or None, run record) of one selftest run, storing only the final state unless the case sets the
    snapshot settings itself; any failure raised by run() (no out_dir: ModelError, RunError or a build's own
    exception) is a 'failed' run."""
    start = time.perf_counter()
    try:
        spec = _as_spec(spec)
        _final_state_only(spec, unset_only=True)
        with warnings.catch_warnings():   # a multi-run case keeps its earlier Results live on purpose (log line only)
            warnings.filterwarnings('ignore', message=_LIVE_RESULTS_WARNING_PATTERN, category=RuntimeWarning)
            results = run(spec, out_dir=run_dir, max_wall_time=max_wall_time, raise_on_failure=False, timing=timing)
    except Exception as exc:   # text only (run() already cleared the frames of the exceptions it re-raises)
        return None, {'status': 'failed', 'wall_time': time.perf_counter() - start, 'message': _error_text(exc),
                      'out_dir': None, 'timing': None, 'vram': None, 'counts': None}
    run_seconds = time.perf_counter() - start
    return results, {'status': results.status, 'wall_time': run_seconds,
                     'message': results._data.summary.get('message', ''),
                     'out_dir': None if run_dir is None else str(run_dir),
                     'timing': _run_timing(results._data.summary, run_seconds),
                     'vram': _run_vram(results._data.summary, _selftest_run_backend(spec)),
                     'counts': _run_counts(results._data.summary), **_run_times(results._data.summary, spec)}


def _run_times(summary, spec):
    """{'times': the times_report.records.run_record of a run} or, when it cannot be made, {'times': None,
    'times_problem': why}: said at the end, no reason to end a self-test of hours. 'history': what _keep_history needs."""
    try:
        machine = dict((summary.get('run_times') or {}).get('machine') or {})
        versions = {**machine.pop('versions', {}), 'call_trace': call_trace()}   # inside the trace
        return {'times': times_records.run_record(summary, {item.name: item.type for item in spec.physics}),
                'history': {'spec': spec, 'machine': machine, 'versions': versions}}
    except Exception as exc:
        return {'times': None, 'times_problem': _error_text(exc)}


def _run_timing(summary, run_seconds):
    """Selftest run 'timing' from its summary.json: build / study seconds (every build and run of a sweep, refinement
    or parity-sector study summed), output seconds (run() after the study: summary, host copies, files = run_seconds -
    summary wall_time; plus the summary results_seconds: derived values and sweep feature results after each study,
    e.g. resonance fits), cells, ticks, cell ticks per second (time_dependent only), the summary 'solvers' record with
    its work counters (a performance baseline for one machine) and the run-time check against the estimate (None
    without a machine profile)."""
    build = summary.get('build') or {}
    study_seconds, ticks, n_cells = summary.get('study_seconds'), summary.get('ticks'), build.get('n_cells')
    time_stepped = (summary.get('model') or {}).get('study_type') == TIME_DEPENDENT_STUDY
    cell_ticks_per_second = (n_cells * ticks / study_seconds
                             if time_stepped and study_seconds and ticks and n_cells else None)
    before_output = summary.get('wall_time')
    build_seconds = summary.get('build_seconds_total')
    results_seconds = float(summary.get('results_seconds') or 0.0)
    return {'build_seconds': build.get('build_seconds') if build_seconds is None else build_seconds,
            'study_seconds': study_seconds,
            'output_seconds': (None if before_output is None
                               else max(run_seconds - before_output, 0.0) + results_seconds),
            'n_cells': n_cells, 'ticks': ticks, 'cell_ticks_per_second': cell_ticks_per_second,
            'solvers': summary.get('solvers') or {}, 'time_check': summary.get('time_check')}


def _run_vram(summary, backend):
    """Selftest run 'vram' from its summary.json: {kept, build_peak, run, external (cuDSS outside the pool):
    {measured_bytes, estimated_bytes, deviation, verdict (builder.estimate_verdict)} or None, deviation, part, verdict,
    beyond_floor (of the worst part: _vram_rank)}; None on cpu / unestimated."""
    build = summary.get('build') or {}
    estimate = build.get('gpu_estimate')
    if backend == 'cpu' or not estimate:   # the cpu ledger traces host numpy: not VRAM
        return None

    def part(measured_bytes, estimated_bytes, deviation, unseen_bytes=0):
        if measured_bytes is None or estimated_bytes is None or deviation is None:
            return None
        return {'measured_bytes': int(measured_bytes), 'estimated_bytes': int(estimated_bytes),
                'unseen_bytes': int(unseen_bytes or 0), 'deviation': deviation}

    breakdown = build.get('gpu_breakdown') or []
    parts = {'kept': part(sum(size for _, size in breakdown) if breakdown else None, estimate.get('gpu_steady'),
                          estimate.get('steady_deviation')),
             'build_peak': part(build.get('gpu_peak_bytes'), estimate.get('gpu_build_peak'),
                                estimate.get('peak_deviation'), estimate.get('peak_unseen_bytes')),
             'run': summary.get('run_memory'), 'external': summary.get('external_memory')}
    if all(value is None for value in parts.values()):
        return None
    for value in parts.values():
        if value is not None:   # a pool mark misses up to unseen_bytes (free blocks stranded before it started)
            unseen_bytes = value.get('unseen_bytes') or 0
            value['verdict'] = estimate_verdict(value['measured_bytes'], value['estimated_bytes'], unseen_bytes)
            value['beyond_floor'] = abs(estimate_gap(value['measured_bytes'], value['estimated_bytes'],
                                                     unseen_bytes)) > ESTIMATE_FLOOR_BYTES
    worst_name, worst = max(((name, value) for name, value in parts.items() if value is not None),
                            key=lambda item: _vram_rank(item[1]))
    return dict(parts, deviation=worst['deviation'], part=worst_name, verdict=worst['verdict'],
                beyond_floor=worst['beyond_floor'])


_VRAM_PART_NAMES = ('kept', 'build_peak', 'run', 'external')


def _vram_rank(part):
    """Sort key of a vram part (or run vram): an 'over' / 'unaccounted' verdict first, then a difference beyond
    ESTIMATE_FLOOR_BYTES, then the larger |deviation|."""
    return bool(part.get('verdict')), bool(part.get('beyond_floor')), abs(part['deviation'])


def _run_counts(summary):
    """Selftest run 'counts' from its summary time_check: {deviation (measured / predicted - 1 of the item with a counter
    that is off the most, signed; 0.0 when none is off by more than 1), item (its label)}; None without counted items."""
    items = [item for item in ((summary.get('time_check') or {}).get('items') or ())
             if item.get('count_ratio') is not None]
    if not items:
        return None
    differing = [item for item in items if abs(item['measured_count'] - item['predicted_count']) > 1.0]
    if not differing:
        return {'deviation': 0.0, 'item': None}
    worst = max(differing, key=lambda item: abs(item['count_ratio'] - 1.0))
    return {'deviation': worst['count_ratio'] - 1.0, 'item': worst['label']}


def _set_worst_deviations(record, run_records):
    """Case / example record vram_deviation / vram_part / vram_verdict (the worst run vram: _vram_rank), vram_max_bytes
    (largest measured part over the runs), count_deviation and count_item (the largest by size); None when no run has one."""
    worst_vram = max((run['vram'] for run in run_records if run.get('vram') and run['vram']['deviation'] is not None),
                     key=_vram_rank, default=None)
    measured_part_bytes = [part['measured_bytes'] for run in run_records if run.get('vram')
                           for part in (run['vram'].get(name) for name in _VRAM_PART_NAMES) if part is not None]
    record['vram_max_bytes'] = max(measured_part_bytes, default=None)
    worst_counts = max((run['counts'] for run in run_records if run.get('counts')),
                       key=lambda part: abs(part['deviation']), default=None)
    record['vram_deviation'] = None if worst_vram is None else worst_vram['deviation']
    record['vram_part'] = None if worst_vram is None else worst_vram.get('part')
    record['vram_verdict'] = None if worst_vram is None else worst_vram.get('verdict')
    record['count_deviation'] = None if worst_counts is None else worst_counts['deviation']
    record['count_item'] = None if worst_counts is None else worst_counts['item']


def _case_estimate_specs(case, available_backends, registry):
    """The specs a registered case will run here (its own and its variants' on available backends) for the estimate;
    [] when its specs() raises (the run reports that)."""
    try:
        specs = list(case.specs().values())
        specs += [spec for variant in case.variants for spec in variant_specs(case, variant, registry).values()]
    except Exception:   # the case run raises it again as the case's 'error'
        return []
    return [spec for spec in specs if _selftest_run_backend(spec) in available_backends]


_TIME_PHASES = ('build', 'study', 'output')
_SECONDS_KEYS = ('seconds_low', 'seconds_guess', 'seconds_high')


def _specs_time_estimate(specs, registry, save_arrays=True):
    """Run-time estimate of a selftest case / example before it runs: the summed estimates of its specs on the stored
    machine profiles -> {seconds_low, seconds_guess, seconds_high (build + study + output), phases {phase: the same
    keys}, n_runs, n_estimated, message, not_estimated, outdated (' (outdated gpu profile)' or '')}; None without
    specs. A failing estimate never stops a selftest (message)."""
    if not specs:
        return None
    phases = {phase: dict.fromkeys(_SECONDS_KEYS, 0.0) for phase in _TIME_PHASES}
    n_estimated, messages, not_estimated, outdated = 0, [], [], ''
    for spec in specs:
        # meshes only: the study estimate takes its memory per run; a failed stage is the run's to report
        estimates = estimate_model(spec, registry, memory=False)
        result = estimates.study_time()
        estimate, message, error = result.estimate, result.message, result.error
        parts = {}
        if estimate is not None:
            overheads, error = estimates.study_overheads(save_arrays)
            parts = dict(overheads, study=estimate)
        if error is not None:
            estimate, message = None, error.typed_text()
        if estimate is None:
            messages.append(message)
            continue
        n_estimated += 1
        for phase, part in parts.items():
            for key in _SECONDS_KEYS:
                phases[phase][key] += getattr(part, key)
        not_estimated.extend(estimate.not_estimated)
        outdated = outdated or estimate.outdated_text()
    totals = {key: sum(phase[key] for phase in phases.values()) for key in _SECONDS_KEYS}
    return dict(totals, phases=phases, n_runs=len(specs), n_estimated=n_estimated,
                message=messages[0] if messages else '', not_estimated=not_estimated, outdated=outdated)


def _study_work_at_build(time_check):
    """Seconds of a run's counter-timed study work done at build (time_check seconds_at_build, e.g. a factorisation in
    finalize); 0.0 without a time_check."""
    return float((time_check or {}).get('seconds_at_build') or 0.0)


def _time_estimate_after(before, run_records, total_seconds):
    """Record 'time_estimate' of a finished case / example: the estimate before it ran and the time split {total,
    build / study / output / other: {seconds, estimate}, study_work_at_build} over its runs (study estimate: at the
    measured counts of the runs with a summary time_check; counter-timed study work done at build moves from build to
    study seconds, so both sides price the same work; build / output: the guesses before; other = the rest, never
    estimated)."""
    timings = [run.get('timing') or {} for run in run_records]
    checks = [timing['time_check'] for timing in timings if timing.get('time_check')]
    phases = (before or {}).get('phases') or {}

    def measured(key):
        return sum(timing.get(key) or 0.0 for timing in timings)

    split = {'total': total_seconds}
    for phase in _TIME_PHASES:
        guess = phases.get(phase, {}).get('seconds_guess') if before and before['n_estimated'] else None
        split[phase] = {'seconds': measured(f'{phase}_seconds'), 'estimate': guess}
    at_build = sum(_study_work_at_build(check) for check in checks)
    split['build']['seconds'] = max(split['build']['seconds'] - at_build, 0.0)
    split['study']['seconds'] += at_build
    split['study_work_at_build'] = at_build
    split['study']['estimate'] = (sum(group['estimated_seconds'] for check in checks for group in check['groups'])
                                  if checks else None)
    split['other'] = {'seconds': max(total_seconds - sum(split[phase]['seconds'] for phase in _TIME_PHASES), 0.0),
                      'estimate': None}
    return {'before': before, 'n_checked_runs': len(checks), 'split': split}


def _fail_on_broken_recipe(record, before) -> None:
    """A passed case / example whose time estimate holds a raising recipe ('recipe failed: ...') fails: a recipe bug
    must not hide as one more not-estimated item."""
    broken = [label for label in (before or {}).get('not_estimated', ()) if 'recipe failed' in label]
    if broken and record.get('status') == 'passed':
        record.update(status='failed', message=f"time recipe raised: {'; '.join(dict.fromkeys(broken))}")


def _device_record(backend=None):
    """{device_id, name, kind, device_total, device_free, budget} [bytes] (summary.json memory names) of the GPU, or of
    the host for backend 'cpu' (budget None); None when the query fails."""
    if backend == 'cpu':
        info, budget = gpu_memory.cpu_device_info(), None
    else:
        try:
            info = gpu_memory.device_info()
        except Exception:   # a report field: a failing query must not cost the report
            return None
        budget = gpu_memory.budget_bytes()
    return {'device_id': info.device_id, 'name': info.name, 'kind': info.kind, 'device_total': info.total_bytes,
            'device_free': info.free_bytes, 'budget': budget}


# ---- analytic examples (selftest --examples) ----
@history_store.paused()
def selftest_examples(out_dir=None, names=None, progress=None, reset=False, timing='basic', all_examples=False) -> dict:
    """run() every examples/**/*.json with a derived reference or an analytic curve (names: only these, relative
    paths or stems) once, on its own backend (one setting backend 'gpu' is skipped without a usable GPU) -> the
    ANALYTIC_REPORT_FILE dict; out_dir -> that file + examples/<path>/ run directories (also partial on an interrupt)
    + CACHE_FILE: without names an example that passed with unchanged file and dependencies is reused (reset True:
    rerun all); progress(event): 'begin', then per example run 'start' and its record (_SelftestPlan; dropped with a
    warning if it raises). Estimates price on an out-of-date stored machine profile too. timing and the times file: as
    selftest. all_examples: then those without a reference too, for their times (status no_reference: neither passed
    nor failed, never reused); how many and their estimate come first, as the event 'no_reference'."""
    timing = checked_level(timing)
    out_dir = None if out_dir is None else Path(out_dir)
    start = time.perf_counter()
    available_backends = _available_backends()
    cache = _selftest_cache(out_dir, available_backends)
    plan = _SelftestPlan(progress, cache)
    examples_plan = _plan_examples(names, cache, cache is not None and not reset and names is None, plan, all_examples)
    times_log = _times_log(out_dir, 'examples', timing, available_backends, cache)
    return _run_examples(out_dir, examples_plan, plan, cache, start, times_log, timing)


def _plan_examples(names, cache, reuse, plan, all_examples=False):
    """Load and sort the selftest examples (those with an analytic comparison; a named one without: KeyError) of the
    examples run (backend 'gpu' without a usable GPU: skipped_backend; cache hits: reused) and add its phase to plan
    -> the plan dict of _run_examples. all_examples: those without one as a second phase, their number and estimate
    told at once (event 'no_reference')."""
    model_paths = _selected_example_paths(names)
    gpu_usable = 'gpu' in _available_backends()
    entries, skipped_backend, named_without_reference, unreferenced = [], [], [], []
    for path in model_paths:
        relative_path = path.relative_to(EXAMPLES_DIR).as_posix()
        entry = {'path': path, 'relative_path': relative_path, 'spec': None, 'load_error': None, 'reused': None,
                 'cache_key': relative_path, 'model_hash': None}
        try:
            entry['spec'] = load_model(path)
        except Exception as exc:   # an unloadable example is an 'error' entry, not a selftest crash
            entry['load_error'] = failed_example_record(relative_path, None, f'loading failed: {_error_text(exc)}', 0.0)
            entry['load_error']['backend'] = None
            entries.append(entry)
            continue
        referenced = has_analytic_comparison(entry['spec'])
        if not referenced and not all_examples:   # not a selftest example
            if names is not None:
                named_without_reference.append(relative_path)
            continue
        if entry['spec'].solver_defaults.backend == 'gpu' and not gpu_usable:
            skipped_backend.append(relative_path)
            continue
        if not referenced:
            unreferenced.append(entry)
            continue
        entry['model_hash'] = file_hash(path)
        if reuse:
            entry['reused'] = cache.reusable_record('examples', entry['cache_key'], entry['model_hash'])
        entries.append(entry)
    if named_without_reference:
        raise KeyError(f"not a selftest example (no derived value with a reference, no analytic curve): "
                       f"{', '.join(named_without_reference)}; run it with: python -m open_sol run <model file>, or "
                       'for its times with --all-examples')
    entries = _untimed_then_fastest(entries, cache, 'examples', lambda entry: entry['cache_key'])
    tests = [('examples', entry['cache_key'], entry['relative_path']) for entry in entries if entry['reused'] is None]
    phase = plan.add_phase('examples', tests, len(entries) - len(tests))
    examples_plan = {'phase': phase, 'entries': entries, 'skipped_backend': skipped_backend, 'unreferenced': [],
                     'unreferenced_phase': None}
    if all_examples:
        registry = get_registry()
        for entry in unreferenced:
            entry['before'] = _specs_time_estimate([entry['spec'].copy()], registry, save_arrays=False)
        estimates = [entry['before'] for entry in unreferenced if entry['before']['n_estimated']]
        plan.emit({'event': 'no_reference', 'n_run': len(unreferenced), 'n_estimated': len(estimates),
                   **{key: sum(estimate[key] for estimate in estimates) for key in _SECONDS_KEYS}})
        unreferenced = _untimed_then_fastest(unreferenced, cache, 'examples', lambda entry: entry['cache_key'])
        examples_plan.update(unreferenced=unreferenced, unreferenced_phase=plan.add_phase(
            'examples without a reference (for their times)',
            [('examples', entry['cache_key'], entry['relative_path']) for entry in unreferenced], 0))
    return examples_plan


def _run_examples(out_dir, examples_plan, plan, cache, start, times_log=None, timing='basic', reused_cases=()):
    """Run the examples of a _plan_examples plan (reused records kept) -> the ANALYTIC_REPORT_FILE dict; out_dir ->
    that file + run directories (also partial on an interrupt) + the cache file; ends times_log."""
    records, reused, report_warnings, unreferenced = [], [], [], []
    skipped_backend = examples_plan['skipped_backend']
    all_ran = False
    interrupt = None   # the KeyboardInterrupt in flight: gets the partial report as .partial_report (CLI counts)
    plan.begin(examples_plan['phase'])
    try:
        for entry in examples_plan['entries']:
            if entry['reused'] is not None:
                reused.append(entry['relative_path'])
                records.append(entry['reused'])
                continue
            record = entry['load_error']
            if record is not None:
                plan.start()
            else:
                entry['before'] = _specs_time_estimate([entry['spec'].copy()], get_registry(), save_arrays=False)
                record, units = _planned_example(entry, plan, out_dir, times_log, timing, report_warnings)
                if cache is not None:
                    cache.store('examples', entry['cache_key'], record, units, entry['model_hash'])
            records.append(record)
            plan.finish(record['wall_time'], record)
        if examples_plan['unreferenced']:
            plan.begin(examples_plan['unreferenced_phase'])
        for entry in examples_plan['unreferenced']:
            record, _units = _planned_example(entry, plan, out_dir, times_log, timing, report_warnings)
            record['status'] = 'no_reference'   # nothing to compare: a run that did not complete says so in its message
            unreferenced.append(record)
            plan.finish(record['wall_time'], record)
        all_ran = True
    except KeyboardInterrupt as exc:
        interrupt = exc
        raise
    finally:   # an interrupt (KeyboardInterrupt) still writes the examples already run
        report_warnings.extend(plan.take_warnings())
        if cache is not None:
            cache.write()
        if not all_ran:
            report_warnings.append(f'interrupted after {len(records) + len(unreferenced)} examples; the report is '
                                   f'partial')
        incomplete = [record['example'] for record in unreferenced if record['run_status'] != 'completed']
        if incomplete:
            report_warnings.append(f"{len(incomplete)} examples without a reference did not complete: "
                                   f"{', '.join(incomplete)}")
        if times_log is not None:
            report_warnings.extend(times_log.end([*reused_cases, *reused], all_ran))
        if skipped_backend:
            report_warnings.append(f'{len(skipped_backend)} examples skipped: they set backend gpu, and there is no '
                                   f'usable GPU (cupy and a CUDA device) here')
        report = analytic_report(records, time.perf_counter() - start, all_ran, report_warnings,
                                 _device_record(), __version__, skipped_backend)
        report.update(n_reused=len(reused), reused=reused, n_no_reference=len(unreferenced),
                      without_reference=unreferenced, times_file=None if times_log is None else str(times_log.path))
        report['report_files'] = [] if out_dir is None else [ANALYTIC_REPORT_FILE]
        if out_dir is not None:
            _write_report_keeping_timings(out_dir / report['report_files'][0], report)
        if interrupt is not None:
            interrupt.partial_report = report
    return report


def _planned_example(entry, plan, out_dir, times_log, timing, warnings):
    """Run one planned example entry with its estimate entry['before'] -> (its record, the code units it used)."""
    plan.start(entry['before'])
    from ..fem.gmsh3d import default_disk_cache_off   # entered before the trace (no gmsh disk hits)
    with default_disk_cache_off(), DependencyTrace() as trace:
        record = _example_run_record(entry['path'], entry['relative_path'], entry['spec'], out_dir,
                                     time.perf_counter(), timing)
    record['time_estimate'] = _time_estimate_after(entry['before'], [record], record['wall_time'])
    _fail_on_broken_recipe(record, entry['before'])
    _set_worst_deviations(record, [record])
    runs = [(None, None, str(entry['path']), record)]
    _keep_history(runs, lambda _variant, _run, spec: history_store.origin(spec, entry['path'], even_paused=True), warnings)
    if times_log is not None:
        times_log.add(times_records.EXAMPLE, entry['relative_path'], record, runs)
    return record, trace.units()


def _selected_example_paths(names):
    """examples/**/*.json (the examples_validate rule), only those named (relative path with or without .json, or
    stem) when names is given; KeyError for a name matching none."""
    model_paths = model_files()
    if names is None:
        return model_paths
    names = [names] if isinstance(names, str) else list(names)

    def keys(path):
        relative_path = path.relative_to(EXAMPLES_DIR).as_posix()
        return {relative_path, relative_path[:-len('.json')], path.stem}

    unknown = [name for name in names if not any(name in keys(path) for path in model_paths)]
    if unknown:
        raise KeyError(f"no example {', '.join(map(repr, unknown))} under {EXAMPLES_DIR} ({len(model_paths)} model "
                       f"files; name one by its relative path, e.g. em/dielectric_scattering, or its stem)")
    return [path for path in model_paths if any(name in keys(path) for name in names)]


def _example_run_record(path, relative_path, spec, out_dir, start, timing='basic'):
    """Report entry of one example: run() on its own backend into out_dir/examples/<path>/ (no arrays, no figures;
    only the final state stored unless an analytic curve reads a snapshot), then its summary compared with the spec's
    tolerances; a raising run is an 'error' entry."""
    run_dir = None if out_dir is None else out_dir / 'examples' / relative_path[:-len('.json')]
    run_backend = solver_backend(spec)
    run_start = time.perf_counter()
    reads_snapshots = any(curve.snapshot is not None for curve in spec.analytic_curves)
    try:
        results = run(path, out_dir=run_dir, save_arrays=False, snapshots=reads_snapshots, raise_on_failure=False,
                      timing=timing)
    except Exception as exc:   # text only (run() cleared the frames of what it re-raises)
        record = failed_example_record(relative_path, spec.title, _error_text(exc), time.perf_counter() - start)
    else:
        run_seconds = time.perf_counter() - run_start
        summary = results.summary()
        results._close(copy_to_host=False)   # free the GPU before the next example; the run directory holds the rest
        record = example_record(relative_path, spec, summary, time.perf_counter() - start,
                                None if run_dir is None else str(run_dir))
        record['timing'] = _run_timing(summary, run_seconds)
        record['vram'] = _run_vram(summary, run_backend)
        record['counts'] = _run_counts(summary)
        record.update(_run_times(summary, spec))
    record['backend'] = run_backend
    return record
