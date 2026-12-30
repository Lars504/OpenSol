"""CPU self-test of method_compare: the choices of a box against those of the settings form, the plan, and the runner
and its report on a made-up child process (no model runs)."""
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

from .schema import SelfTestCase
from .selftest_helpers import SubChecks, no_runs

_STEP = 'solver:heat:linear'
# The child: what it does is the name of the choice in its folder name. It writes what a real one leaves behind.
_CHILD = r'''
import json, os, signal, subprocess, sys, time
folder = os.path.dirname(sys.argv[1])
name = os.path.basename(folder)
def write(value, seconds, unconverged=0, extra=()):
    runs = []
    for index in (1, 2):
        os.makedirs(os.path.join(folder, f'run_{index}'), exist_ok=True)
        steps = {'solver:heat:linear': {'seconds': seconds / 2, 'phases': {'solve': {
            'calls': 3, 'seconds': seconds / 2, 'build_seconds': 0.0, 'clock': 'exact'}}}}
        summary = {'status': 'completed', 'message': '', 'wall_time': seconds, 'build_seconds_total': seconds / 4,
                   'study_seconds': seconds / 2, 'derived': {'T_mean': value},
                   'meshes': [{'name': 'mesh', 'cells': 2000, 'elements': None}],
                   'solvers': {'heat': {'roles': {'linear': {'counters': {'unconverged_solves': unconverged}}}}},
                   'run_times': {'steps': steps, 'machine': None, 'wall_seconds': seconds,
                                 'not_covered_seconds': seconds / 2}}
        with open(os.path.join(folder, f'run_{index}', 'summary.json'), 'w') as handle:
            json.dump(summary, handle)
        runs.append({'folder': f'run_{index}', 'status': 'completed', 'cold': index == 1, 'process_seconds': seconds,
                     'cpu_seconds': seconds, 'memory': {'baseline_bytes': 1 << 20, 'peak_bytes': 3 << 20,
                                                        'method': 'reset'},
                     'residuals': {'solver:heat:linear': {'last': 1e-9, 'largest': 2e-9, 'solves': 3}}
                     if index == 1 and 'pcg' in name else {}})
    with open(os.path.join(folder, 'result.json'), 'w') as handle:
        json.dump({'status': 'done', 'runs': runs, 'reason': '', 'code': None}, handle)
if 'banded' in name:
    write(300.0, 2.0)
elif 'pcg_double_jacobi' in name:
    write(303.0, 0.5)
elif 'pcg_double_multigrid' in name:
    write(300.0 * (1 + 1e-9), 1.0)
elif 'pcg_mixed_jacobi' in name:
    write(300.0, 0.1, unconverged=2)
elif 'pcg_single_jacobi' in name:
    if sys.platform == 'win32':
        os._exit(3)
    os.kill(os.getpid(), signal.SIGKILL)
elif 'scipy_splu' in name:   # hangs, and so does what it started
    beat = "import sys, time\nwhile True:\n    open(sys.argv[1], 'a').write('.')\n    time.sleep(0.01)"
    subprocess.Popen([sys.executable, '-S', '-c', beat, os.path.join(folder, 'beat')])
    time.sleep(60)
'''


def _model():
    from ..io.model_io import load_model
    from ..method_compare.targets import model_path
    return load_model(model_path('heat_line'))


def _check_catalog(checks):
    """The solver types of the choices are those the settings form offers, on every backend and mesh kind here."""
    from ..app_state.tree import solver_candidates
    from ..method_compare.catalog import box_choices, find_box
    from .schema import get_registry
    registry, spec = get_registry(), _model()
    choices, not_offered = box_choices(spec, registry, find_box(spec, registry, _STEP), ask_device=False)
    offered = {solver_type.name for role, solver_type, reason in solver_candidates(spec, registry)
               if role == 'linear' and not reason}
    checks.add('catalogue_types', {choice.solver_type for choice in choices} == offered, sorted(offered))
    checks.add('catalogue_in_use', [choice.label for choice in choices if choice.in_use] == ['banded'])
    checks.add('catalogue_labels', len({choice.row for choice in choices}) == len(choices), len(choices))
    checks.add('catalogue_reasons', all(entry['reason'] for entry in not_offered), len(not_offered))


def _check_plan(checks):
    from ..method_compare.runner import Comparison, Settings
    from ..method_compare.targets import refine_meshes, sizes_of
    spec = _model()
    comparison = Comparison(spec, _STEP, Settings(choices=('pcg:double/*',), sizes=tuple(sizes_of((1, 2, 4)))))
    rows = [(case['size'], case['row']) for case in comparison.planned]
    checks.add('plan', len(rows) == 9 and rows[0] == (0, 'banded (in use)') and rows[3][0] == 1, rows)
    checks.add_raises('unknown_choice', lambda: Comparison(spec, _STEP, Settings(choices=('mumsp',))))
    checks.add_raises('unknown_step', lambda: Comparison(spec, 'solver:heat:eigen'))
    refined = _model()
    refined.meshes[0].dx, refined.meshes[0].mode = 1e-6, 'nonuniform'
    refine_meshes(refined, 4)
    checks.add_relative('refined_length', refined.meshes[0].dx, 0.25e-6, 1e-15)
    fixed = _model()
    fixed.meshes[0].dx, fixed.meshes[0].mode, fixed.meshes[0].wavelength_min = None, 'auto', None
    checks.add_raises('nothing_to_refine', lambda: refine_meshes(fixed, 2))


def _check_runner(checks, folder):
    """The made-up child ends in every way a real one can."""
    from ..method_compare import report
    from ..method_compare.catalog import solver_boxes
    from ..method_compare.runner import Comparison, Settings, largest_box
    from ..method_compare.targets import sizes_of
    from .schema import get_registry
    script = folder / 'fake_child.py'
    script.write_text(_CHILD, encoding='utf-8')
    choices = ('pcg:double/*', 'pcg:mixed/jacobi', 'pcg:single/jacobi', 'sparse_direct:scipy_splu')

    def command(case_file):
        return [sys.executable, '-S', str(script), str(case_file)]

    comparison = Comparison(_model(), _STEP, Settings(choices=choices, timeout=1.5), command=command)
    record = comparison.run(folder / 'all')
    status = {case['choice'] or 'baseline': case['status'] for case in record['cases']}
    ended = 'crashed' if sys.platform == 'win32' else 'killed'
    checks.add('statuses', status == {'baseline': 'ok', 'pcg:double/jacobi': 'ok', 'pcg:double/multigrid': 'ok',
                                      'pcg:mixed/jacobi': 'not_converged', 'pcg:single/jacobi': ended,
                                      'sparse_direct:scipy_splu': 'timeout'}, status)
    best = record['cases'][record['conclusion']['sizes'][0]['fastest']]
    checks.add('best_is_the_same', best['choice'] == 'pcg:double/multigrid', best['choice'])
    wrong = next(case for case in record['cases'] if case['choice'] == 'pcg:double/jacobi')
    checks.add('flagged', report.verdict(wrong, record) == ('faster, but other results', 'warning'))
    checks.add_relative('difference', wrong['difference']['largest'], 0.01, 1e-12)
    checks.add_relative('box_seconds', report.median(wrong, 'box'), 0.25, 1e-12)
    stored = json.loads((folder / 'all' / report.JSON_FILE).read_text(encoding='utf-8'))
    checks.add('stored_record', report.lines(stored) == report.lines(record))
    n_lines = len((folder / 'all' / report.CSV_FILE).read_text(encoding='utf-8').splitlines())
    checks.add('csv', n_lines == 1 + len(record['cases']) + 4, n_lines)
    checks.add('page', (folder / 'all' / report.PAGE_FILE).is_file())
    residuals = [row['texts'][report.TABLE_COLUMNS.index('True residual')] for row in report.table(record)]
    checks.add('residual_or_not_known', residuals[:2] == ['not known', '2.0e-09'] and residuals[-1] == '', residuals)
    earlier = Comparison(_model(), _STEP, Settings(against=str(folder / 'all'))).record['stored']
    checks.add('against_a_comparison', (earlier['run']['total'], len(earlier['cases']), earlier['model_differences'])
               == (2.0, 4, []) and largest_box(folder / 'all', solver_boxes(_model(), get_registry())).key == _STEP,
               earlier)
    beat = next((folder / 'all' / 'cases').glob('*/beat'))
    size = beat.stat().st_size
    time.sleep(0.1)
    checks.add('nothing_left_running', beat.stat().st_size == size > 0, size)

    sizes = tuple(sizes_of((1, 2)))
    settings = Settings(choices=('pcg:double/multigrid', 'pcg:mixed/jacobi'), sizes=sizes)
    comparison = Comparison(_model(), _STEP, settings, command=command)
    checks.add('long_series_counts', '= 3 methods (the one in use and 2 others) x 2 mesh sizes' in report.plan_lines(
        comparison.record, comparison.planned, None)[1])
    record = comparison.run(folder / 'sizes')
    states = [row['texts'][1] for row in report.table(record)]
    checks.add('hopeless_not_run_finer', states == ['done', 'done', 'not converged', 'done', 'done',
                                                    'skipped: did not converge at x1'], states)

    cancel = threading.Event()

    def cancel_second(running):
        if running.record['cases'][1]['status'] == 'running':
            cancel.set()

    comparison = Comparison(_model(), _STEP, Settings(choices=('*splu', 'pcg:double/*')), command=command,
                            on_change=cancel_second)
    record = comparison.run(folder / 'cancelled', cancel)
    checks.add('cancelled', record['state'] == 'cancelled' and [case['status'] for case in record['cases']] == [
        'ok', 'cancelled', 'cancelled', 'cancelled'], [case['status'] for case in record['cases']])


def _check_residuals(checks):
    """The true residual of a direct and an iterative solve, not known where the matrix was changed meanwhile; the time
    of a check is not in the times of a case."""
    import numpy as np
    import scipy.sparse

    from ..core import run_times
    from ..method_compare import report
    from ..solvers.pcg import PCGSolver
    from ..solvers.residual_check import CHECK_PHASE, collecting
    from ..solvers.timed_direct import TimedDirectSolver
    matrix = scipy.sparse.diags([-1.0, 2.5, -1.0], [-1, 0, 1], shape=(40, 40), format='csr')
    rhs, solution = np.random.default_rng(0).random(40), np.zeros(40, dtype=np.float32)
    direct, changed = (TimedDirectSolver(back_end='scipy_splu', backend='cpu') for _ in range(2))
    iterative = PCGSolver(precision='single', tolerance=1e-4, backend='cpu')
    direct.flow_step, changed.flow_step, iterative.flow_step = 'solver:a:linear', 'solver:b:linear', _STEP
    with run_times.recording() as times, collecting() as found:
        direct.factorize_host(matrix, real=True).solve_host_block(np.stack([rhs, 2.0 * rhs], axis=1))
        own = matrix.copy()
        factor = changed.factorize_host(own, real=True)
        own.data *= 2.0
        factor.solve_host(rhs)
        iterative.factorize(matrix.astype(np.float32))
        iterative.solve(rhs.astype(np.float32), solution)
    checks.add('residual_steps', sorted(found) == ['solver:a:linear', _STEP]
               and found['solver:a:linear']['solves'] == 2, sorted(found))
    checks.add_bound('residual_direct', found['solver:a:linear']['largest'], 1e-14)
    single = rhs.astype(np.float32).astype(float)
    checks.add_relative('residual_iterative', found[_STEP]['last'], np.linalg.norm(
        single - matrix @ solution.astype(float)) / np.linalg.norm(single), 1e-9)
    record = times.record()
    seconds = record['steps']['output']['phases'][CHECK_PHASE]['seconds']
    run = report.run_record({}, {'wall_time': 3.0, 'build_seconds_total': 1.0, 'study_seconds': 2.0,
                                 'run_times': record}, _STEP)
    checks.add('check_not_in_the_times', seconds > 0.0 and run['total'] == 3.0 - seconds
               and run['study'] == 2.0 - seconds, run)


def _check_growth(checks):
    """Times made of a power of the cells give that power, from three sizes on."""
    from ..method_compare import report

    def record(cells):
        cases = [{'number': n, 'size': n, 'row': 'a', 'code': 'this', 'status': 'ok', 'cells': count, 'elements': None,
                  'memory': {'peak_bytes': 0, 'run_bytes': 1000 * count},
                  'times': {'total': {'median': 1e-6 * count ** 1.5}, 'box': None}} for n, count in enumerate(cells)]
        return {'sizes': [{'elements': None} for _ in cells], 'cases': cases}
    entry = report.growth(record((10_000, 80_000, 640_000)))[0]
    checks.add_relative('time_exponent', entry['time'], 1.5, 1e-10)
    checks.add_relative('memory_exponent', entry['memory'], 1.0, 1e-10)
    checks.add('two_sizes_say_nothing', report.growth(record((10_000, 80_000))) == [])


def _check_differences(checks):
    from ..method_compare.differences import compare_runs, eigenvalue_difference

    def table(values):
        return {'results': {'em.modes': {'kind': 'table', 'columns': ['number', 'frequency', 'frequency_imag'],
                                         'rows': [[n, value.real, value.imag] for n, value in enumerate(values)]}}}
    found = eigenvalue_difference(table((3.0 + 0j, 1.0 + 1e-3j, 2.0 + 0j)), table((1.0 + 0j, 2.0 + 0j, 3.0 + 0j)), [])
    checks.add_relative('eigenvalues_by_nearest', found['largest'], 1e-3, 1e-12)
    nothing = compare_runs('', {}, '', {}, same_mesh=False)
    checks.add('nothing_to_compare', nothing['same'] is None and nothing['largest'] is None)


def _check_method_compare(results_by_name):
    del results_by_name
    checks = SubChecks()
    _check_catalog(checks)
    _check_plan(checks)
    _check_growth(checks)
    _check_residuals(checks)
    _check_differences(checks)
    with tempfile.TemporaryDirectory() as folder:
        _check_runner(checks, Path(folder))
    return checks.result()


METHOD_COMPARE_SELFTEST_CASES = (
    SelfTestCase(
        name='method_compare',
        label='Comparing solver choices',
        description='CPU, no model run: the choices of a solver box are those the settings form offers; cases that '
                    'finish, do not converge (then not run on finer meshes), give other results, are killed, hang or '
                    'are cancelled (a made-up child process) are recorded as such, leave no process behind, and only '
                    'one with the same results is called the fastest; true residuals of solves; growth from three '
                    'sizes on. error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_method_compare,
        backends=('cpu',),
        max_wall_time=30.0),
)
