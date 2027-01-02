"""Analytic example check (selftest --examples, CPU): per-example records of the derived-value, analytic-curve and
derived-curve errors against their tolerances, flags and the ranked report; api.selftest_examples runs the examples."""
import math

from ..core.constants import TENSOR_MESH
from .analytic import parameters_with
from .expressions import ExpressionError, evaluate_scalar
from .reference_check import EXACT_ERROR, NO_REFERENCE, comparison_entries, worst_error
from .schema import MESH_KIND_DEFAULTS

ANALYTIC_REPORT_FILE = 'selftest_report_analytic.json'   # each example once, on its own backend
EXAMPLE_STATUSES = ('passed', 'failed', 'error', 'no_tolerance')
FLAGS = ('over_tolerance', 'nonfinite', 'not_compared', NO_REFERENCE, 'suspicious_exact', 'sweep_not_converging')
_FAILING_FLAGS = ('over_tolerance', 'nonfinite', 'not_compared', NO_REFERENCE)   # fail an entry that has a tolerance


def has_analytic_comparison(spec):
    """True when spec has a derived value or derived curve with a reference, or an analytic curve."""
    return (any(item.reference is not None for item in spec.derived_values + spec.derived_curves)
            or bool(spec.analytic_curves))


def failed_example_record(name, title, message, wall_time, out_dir=None, run_status=None):
    """Report entry of an example that did not complete (load failure, run raised or status other than completed)."""
    return {'example': name, 'title': title, 'status': 'error', 'run_status': run_status, 'message': message,
            'wall_time': wall_time, 'out_dir': out_dir, 'worst_ratio': None, 'flags': [], 'derived': [],
            'curves': []}


def example_record(name, spec, summary, wall_time, out_dir=None):
    """Report entry of one example run (summary: its summary.json dict): every derived value with a reference, every
    analytic curve and every derived curve with a reference (in 'curves', kind 'derived_curve') with error, tolerance,
    ratio and flags; status passed / failed / error / no_tolerance."""
    run_status = summary.get('status')
    if run_status != 'completed':
        return failed_example_record(name, spec.title, f"run status {run_status}: {summary.get('message') or ''}",
                                     wall_time, out_dir, run_status)
    sweep = summary.get('sweep')
    order = _refinement_order(spec, sweep)
    derived, curves = comparison_entries(spec, summary)
    entries = derived + curves
    for entry in entries:
        if _not_converging(entry.get('per_value_error', ()), order):
            entry['flags'].append('sweep_not_converging')
    toleranced = [entry for entry in entries if entry['tolerance'] is not None]
    failing = [entry for entry in toleranced if any(flag in _FAILING_FLAGS for flag in entry['flags'])]
    status = 'failed' if failing else 'passed' if toleranced else 'no_tolerance'
    message = '; '.join(f"{entry['kind']} {entry['name']}: error {_text(entry['error'])} vs tolerance "
                        f"{_text(entry['tolerance'])} ({', '.join(entry['flags'])})" for entry in failing)
    ratios = [entry['ratio'] for entry in toleranced]   # the largest; NaN where one has no value
    return {'example': name, 'title': spec.title, 'status': status, 'run_status': run_status,
            'message': message or (summary.get('message') or ''), 'wall_time': wall_time, 'out_dir': out_dir,
            'worst_ratio': worst_error(ratios) if ratios else None,
            'flags': [flag for flag in FLAGS if any(flag in entry['flags'] for entry in entries)],
            'derived': derived, 'curves': curves}


def analytic_report(records, wall_time, all_ran, warnings, device, version, skipped_backend=()):
    """ANALYTIC_REPORT_FILE content: counts, the gpu examples skipped without a usable GPU, the toleranced entries
    ranked by error / tolerance (non-finite first), the others by error, and every example record."""
    counts = {status: sum(1 for record in records if record['status'] == status) for status in EXAMPLE_STATUSES}
    ranked, untoleranced = [], []
    for record in records:
        for entry in record['derived'] + record['curves']:
            row = {'example': record['example'], 'kind': entry['kind'], 'name': entry['name'], 'error': entry['error'],
                   'tolerance': entry['tolerance'], 'ratio': entry['ratio'], 'flags': entry['flags']}
            (untoleranced if entry['tolerance'] is None else ranked).append(row)
    ranked.sort(key=lambda row: _rank_key(row['ratio']))
    untoleranced.sort(key=lambda row: _rank_key(row['error']))
    return {'open_sol_version': version, 'passed': all_ran and counts['failed'] == 0 and counts['error'] == 0,
            'n_examples': len(records), 'n_passed': counts['passed'], 'n_failed': counts['failed'],
            'n_error': counts['error'], 'n_no_tolerance': counts['no_tolerance'], 'n_skipped_backend': len(skipped_backend),
            'skipped_backend': list(skipped_backend), 'wall_time': wall_time, 'device': device, 'warnings': list(warnings),
            'ranking': ranked, 'without_tolerance': untoleranced, 'examples': records}


# ---- mesh-refinement sweeps ----
def _refinement_order(spec, sweep):
    """Sweep value indices from the coarsest to the finest mesh when the swept parameter changes a used mesh's cell
    size (mesh dx, auto mode: 1 / points_per_wavelength; ordered by the first used mesh's), else None."""
    if sweep is None or spec.study.sweep is None or len(sweep.get('values') or []) < 2:
        return None
    sizes = []
    for value in sweep['values']:
        parameters = parameters_with(spec, sweep['parameter'], value)
        try:
            sizes.append(tuple(_cell_size(mesh_spec, parameters) for mesh_spec in spec.used_meshes()))
        except (ExpressionError, ZeroDivisionError, TypeError):
            return None
    if len(set(sizes)) < 2:
        return None
    return sorted(range(len(sizes)), key=lambda index: [-size for size in sizes[index]])


def _cell_size(mesh_spec, parameters):
    """Cell size measure of a MeshSpec over the parameters: dx, auto mode 1 / points_per_wavelength (null: the kind
    default)."""
    if mesh_spec.mode != 'auto':
        return evaluate_scalar(mesh_spec.dx, parameters)
    points = mesh_spec.points_per_wavelength
    if points is None:
        points = MESH_KIND_DEFAULTS.get(mesh_spec.kind, MESH_KIND_DEFAULTS[TENSOR_MESH])['points_per_wavelength']
    return 1.0 / evaluate_scalar(points, parameters)


def _not_converging(errors, order):
    """True when a mesh-refinement sweep's error at the finest mesh is not below the one at the coarsest (finite
    errors only; never when every error is at round-off level, below EXACT_ERROR)."""
    if order is None:
        return False
    ordered = [errors[index] for index in order if index < len(errors) and math.isfinite(errors[index])]
    return len(ordered) >= 2 and ordered[-1] >= ordered[0] and max(ordered) >= EXACT_ERROR


# ---- numbers ----
def _rank_key(number):
    """Sort key: non-finite (or None) first, then descending; cached records hold 'nan' / 'inf' as strings."""
    number = None if number is None else float(number)
    if number is None or not math.isfinite(number):
        return (0, 0.0)
    return (1, -number)


def _text(number):
    return 'n/a' if number is None else f'{number:.4g}'
