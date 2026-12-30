"""Mesh refinement levels of one study (S7.7, StudySpec.adaptation): build and run the study per level, error
indicator, stop rule (target derived value and / or the HFSS-style max |delta S| of S-matrix solvers), the next level's
meshes ('adaptive' axis bands / triangle and gmsh tetrahedron size points, or the 'uniform' sequence) and the
convergence report (summary 'convergence', convergence.json) with a Richardson estimate over the last three levels."""
import math
from dataclasses import dataclass, replace

import numpy as np

from ..core import gpu_memory, host_memory, run_times
from ..core.backend import to_host
from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.error_indicators import interpolation_indicator, relative_field
from ..core.renderer import primary_field_info
from .expressions import evaluate_parameters
from .geometry import resolve_geometry
from .mesh_refinement import (adaptive_mesh_problem, adaptive_mesh_spec, frozen_mesh_spec, refined_axes,
                              uniform_mesh_spec, window_cells, window_widths)
from .meshing import awaits_built_mesh, backend_memory, built_mesh_estimates, estimate_mesh, fitted_memory_estimate
from .schema import memory_check_level, solver_backend
from .session import live_snapshot_index, snapshot_solution_names
from .solver_hooks import ErrorIndicatorSolver, ScatteringSolver
from .study import (LogEvent, _StageProgress, _build_and_run, _collect_baseline, _emit_study_failed,
                    _failure_message, _fail_sweep_setup, _record_failure, release_session, summed_runs)

# stop reasons of the convergence report ('converged' alone means converged)
STOP_REASONS = ('converged', 'max_levels', 'max_cells', 'memory', 'no_refinement', 'not_finite', 'cancelled',
                'failed')
_RICHARDSON_MAX_ORDER = 64.0   # largest order in cells the Richardson fit searches
_RICHARDSON_BISECTIONS = 200


@dataclass
class _Setup:
    """Resolved StudySpec.adaptation of a run: the spec's AdaptationSpec, base parameters, refined mesh names and the
    model dimension (the 'uniform' size factor growth^(-1 / dimensions))."""
    adaptation: object
    parameters: dict
    meshes: list
    dimensions: int


def run_adaptation(spec, registry, build, emit, control, service, on_session):
    """Build and run the study on the model's meshes, then on refined meshes until the target derived value converges
    (or max_levels / max_cells / the memory budget stops it) -> the last level's summary + 'convergence' (its session
    stays live), or None after a failure of level 0 (StudyFailed emitted as for a single run). One study._build_and_run
    per level; the releases collect only objects made since the first (study._collect_baseline)."""
    try:
        setup = _setup(spec, registry)
    except Exception as exc:   # text only; reported through the build path with the node paths
        _fail_sweep_setup(spec, registry, build, emit, on_session, _record_failure(exc), what='mesh refinement')
        return None
    adaptation = setup.adaptation
    stages = _StageProgress(emit, [_stage_name(level) for level in range(adaptation.max_levels + 1)])
    level_spec, levels, kept_snapshots, estimates = spec, [], [], None
    last_summary, last_spec, previous = None, spec, None   # previous: the last computed level's live session
    stop_reason, message, started = 'max_levels', '', False
    previous_scattering, delta_s_tolerance = None, None   # S matrices of the last level; delta_s once level 0 has S
    level_runs = []   # [(label, summary)] of every computed level (summed_runs)
    last_kept_start = 0   # start of the last computed level's snapshots in kept_snapshots

    def first_estimates(built):   # level 0, before its run: after the build, which validated the spec
        nonlocal estimates
        estimates = {mesh_spec.name: estimate_mesh(level_spec, setup.parameters, registry, mesh_spec.name)
                     for mesh_spec in level_spec.used_meshes()}
        emit(LogEvent('info', f'mesh refinement level 0: {_cells_text(estimates, setup.meshes)}'))

    with _collect_baseline(on_session):
        for level in range(adaptation.max_levels + 1):
            if level > 0:
                if control.checkpoint_cancelled(service):
                    stop_reason, message = 'cancelled', f'cancelled before level {level}'
                    break
                emit(LogEvent('info', f'mesh refinement level {level}: {_cells_text(estimates, setup.meshes)}'))
            with run_times.pass_(f'level {level}'):
                outcome = _build_and_run(level_spec, registry, build, emit, control, service, on_session,
                                         previous=previous, started=started,
                                         prepare=first_estimates if level == 0 else None,
                                         run_emit=stages.stage_emit(_stage_name(level)),
                                         label=f'level {level}: ' if level > 0 else '')
            started, session, previous = outcome.started, outcome.session, None
            if outcome.failure is not None:
                if level == 0:   # the user's spec: fails the study like a single run (a non-OOM run keeps its session)
                    _emit_study_failed(emit, outcome.failure, session)
                    return None
                if session is not None:   # a half-run level must not pose as the results
                    release_session(on_session, session, emit)
                stop_reason, message = 'failed', outcome.failure.message
                break
            summary = outcome.summary
            level_runs.append((f'level {level}', summary))
            levels.append(_level_record(level, estimates, setup.meshes, summary, adaptation.target, levels, session))
            scattering = scattering_matrices(session)
            levels[-1]['delta_s'] = None if previous_scattering is None else max_delta_s(previous_scattering,
                                                                                         scattering)
            previous_scattering = scattering
            if level == 0 and adaptation.delta_s is not None:
                if scattering:
                    delta_s_tolerance = float(adaptation.delta_s)
                else:
                    emit(LogEvent('warning', 'mesh refinement: delta_s is set but no physics reports S matrices (no '
                                             'port excitations); only the target stops the refinement'))
            last_summary, last_spec, previous = summary, level_spec, session
            if summary['status'] == 'cancelled':
                stop_reason, message = 'cancelled', f'level {level} was cancelled'
                break
            if not adaptation.target and delta_s_tolerance is None:
                stop_reason, message = 'not_finite', 'no target and no S matrices for delta_s: nothing to converge'
                break
            stop_reason, message = level_stop(
                [record['value'] for record in levels] if adaptation.target else None, adaptation.tolerance, level,
                adaptation.max_levels, delta_s_values=[record['delta_s'] for record in levels],
                delta_s_tolerance=delta_s_tolerance)
            if stop_reason is None:
                indicator_totals = {}
                next_spec, next_estimates, stop_reason, message = _next_level(session, level_spec, setup, estimates,
                                                                              registry, emit, indicator_totals)
                levels[-1]['indicator_total'] = (float(sum(indicator_totals.values())) if indicator_totals
                                                 else None)
            if stop_reason is not None:
                break
            if adaptation.keep_levels:
                last_kept_start = len(kept_snapshots)
                kept_snapshots += [replace(snapshot, label=f'level {level}' + (f': {snapshot.label}' if snapshot.label
                                                                                else ''), live=False, solutions={})
                                   for snapshot in session.snapshots]   # solutions belong to that level's solvers
            level_spec, estimates = next_spec, next_estimates
        if previous is None and stop_reason == 'failed':
            # building the failed level closed the last computed one: run that one again so its fields stay live
            last_level = len(levels) - 1
            emit(LogEvent('info', f'mesh refinement: running level {last_level} again for its fields'))
            with run_times.pass_(f'level {last_level} again'):
                outcome = _build_and_run(last_spec, registry, build, emit, control, service, on_session,
                                         started=started, run_emit=stages.stage_emit(_stage_name(last_level)),
                                         label=f'rerun of level {last_level}: ')
            if outcome.failure is None:
                previous, last_summary = outcome.session, outcome.summary
                level_runs.append((f'level {last_level} again', outcome.summary))
                del kept_snapshots[last_kept_start:]   # its own snapshots are live again
            else:
                if outcome.session is not None:
                    release_session(on_session, outcome.session, emit)
                emit(LogEvent('warning', f'mesh refinement: {outcome.failure.message}; no fields are live'))
    summary = dict(last_summary)   # level 0 ran: its failures returned (or raised) above
    report = convergence_report(adaptation, setup, levels, stop_reason, message, last_spec)
    summary['convergence'] = report
    summary.update(summed_runs(level_runs))
    if previous is None:   # the failed level's rerun of the last computed one failed too: no session is live
        summary['snapshot_times'], summary['snapshot_labels'], summary['live_snapshot'] = [], [], None
        summary['snapshot_solutions'] = []
    elif kept_snapshots:
        previous.snapshots[:0] = kept_snapshots
        summary['snapshot_times'] = [float(snapshot.time) for snapshot in previous.snapshots]
        summary['snapshot_labels'] = [snapshot.label for snapshot in previous.snapshots]
        summary['live_snapshot'] = live_snapshot_index(previous.snapshots)
        summary['snapshot_solutions'] = snapshot_solution_names(previous.snapshots)
    if stop_reason == 'cancelled':
        summary['status'] = 'cancelled'
    emit(LogEvent('info' if report['converged'] else 'warning', f"mesh refinement: {report['message']}"))
    summary['sweep'], summary['sweep_index'] = None, None
    return summary


def _setup(spec, registry):
    """_Setup of spec.study.adaptation; ValueError when its meshes cannot be refined that way."""
    adaptation = spec.study.adaptation
    parameters = evaluate_parameters(spec.parameters)
    meshes = list(adaptation.meshes) or [mesh_spec.name for mesh_spec in spec.used_meshes()]
    if adaptation.method == 'adaptive':
        for name in meshes:   # 3D swept prisms refused (mesh_refinement module header)
            problem = adaptive_mesh_problem(spec, spec.mesh_by_name(name), parameters)
            if problem:
                raise ValueError(problem)
        refined_axes(spec, parameters)   # evaluates the domain map
    return _Setup(adaptation, parameters, meshes, spec.dimensions)


def _stage_name(level):
    return f'Mesh level {level}'


def _cells_text(estimates, meshes):
    """'mesh: 40,000 cells' per refined mesh (the others named 'fixed')."""
    return ', '.join(f"{name}: {estimate.n_cells:,} {'elements' if estimate.kind != TENSOR_MESH else 'cells'}"
                     f"{'' if name in meshes else ' (fixed)'}" for name, estimate in estimates.items())


def _level_record(level, estimates, meshes, summary, target, previous_levels, session):
    """Convergence-report row of one level: cells (padding included) and window cells per mesh (triangles: the built
    elements), refined_cells (window cells of the refined meshes: the Richardson N), the target value and its relative
    change, every derived value, study seconds and the estimated gpu_steady of the build."""
    value = float(summary['derived'].get(target, math.nan))
    previous = previous_levels[-1]['value'] if previous_levels else None
    estimate_record = (session.build_memory or {}).get('estimate') or {}
    cells, window = _built_counts(session, estimates)
    return {'level': level, 'cells': cells, 'window_cells': window, 'n_cells': int(sum(cells.values())),
            'refined_cells': int(sum(window[name] for name in meshes if name in window)),
            'value': value, 'relative_change': None if previous is None else relative_change(previous, value),
            'derived': {name: float(item) for name, item in summary['derived'].items()},
            'study_seconds': float(summary.get('study_seconds') or 0.0),
            'gpu_steady': estimate_record.get('gpu_steady'), 'status': summary['status'],
            'delta_s': None, 'indicator_total': None}   # set by run_adaptation (max |delta S|, raw eta^2 sum)


def _next_level(session, level_spec, setup, estimates, registry, emit, indicator_totals=None):
    """(next level's spec, its {mesh: estimate}, None, '') or (None, None, stop reason, message): refined meshes, then
    the growth, max_cells and memory-budget checks of that spec (CPU estimates; element meshes over the budget are
    built first and judged on their counts); indicator_totals (a dict) gets the
    raw eta^2 sum per (mesh, physics) of the 'adaptive' indicators."""
    adaptation = setup.adaptation
    try:
        next_spec = level_spec.copy()
        shapes = resolve_geometry(level_spec, setup.parameters, errors={})
        for name in setup.meshes:
            frozen = frozen_mesh_spec(level_spec, level_spec.mesh_by_name(name), setup.parameters, registry, shapes)
            if adaptation.method == 'uniform':
                refined = uniform_mesh_spec(frozen, adaptation.growth ** (-1.0 / setup.dimensions))
            else:
                parts = mesh_indicator(session, level_spec, name, estimates[name], registry, emit,
                                       totals=indicator_totals)
                triangle_mesh, order = _built_elements(session, level_spec, name)
                adapted = adaptive_mesh_spec(level_spec, frozen, estimates[name], parts, adaptation.growth,
                                             adaptation.anisotropic, setup.parameters, registry, shapes,
                                             triangle_mesh=triangle_mesh, element_order=order)
                if adapted is None:
                    emit(LogEvent('warning', f"mesh refinement: the error indicator of mesh '{name}' is zero "
                                             'everywhere; it is not refined'))
                    continue
                refined = adapted[0]
            next_spec.meshes = [refined if mesh_spec.name == name else mesh_spec for mesh_spec in next_spec.meshes]
        next_estimates = {mesh_spec.name: estimate_mesh(next_spec, setup.parameters, registry, mesh_spec.name)
                          for mesh_spec in next_spec.used_meshes()}
        current = sum(estimate.n_cells for estimate in estimates.values())
        planned = sum(estimate.n_cells for estimate in next_estimates.values())

        def memory_problem(level_estimates):   # as the level's build judges it: an over-budget study default resolves
            return _memory_problem(level_spec, fitted_memory_estimate(   # without its study (D1 4b)
                next_spec, setup.parameters, registry, level_estimates, gpu_memory.budget_bytes())[0])

        problem = memory_problem(next_estimates)
        if (problem and any(awaits_built_mesh(estimate) for estimate in next_estimates.values())
                and next_level_stop(current, planned, adaptation.max_cells)[0] is None):
            # over the budget on estimated counts only: mesh the level (kept for its build), judge the real counts
            problem = memory_problem(built_mesh_estimates(next_spec, setup.parameters, registry, next_estimates,
                                                          log=lambda level, text: emit(LogEvent(level, text))))
    except Exception as exc:
        if gpu_memory.is_out_of_memory(exc):
            raise
        return None, None, 'failed', f'the next level could not be planned: {_failure_message(exc)}'
    stop_reason, message = next_level_stop(current, planned, adaptation.max_cells, problem)
    return (next_spec, next_estimates, None, '') if stop_reason is None else (None, None, stop_reason, message)


def _built_elements(session, spec, mesh_name) -> tuple:
    """(fem TriangleMesh / TetrahedronMesh, smallest element order of its physics' solvers (default 2)) of a built
    element mesh; (None, 2) for a tensor mesh."""
    domain = session.domains.get(mesh_name)
    if domain is None or domain.grid_kind not in (TRIANGLE_MESH, TETRAHEDRON_MESH):
        return None, 2
    orders = [int(getattr(session.physics[physics.name], 'order', 2)) for physics in spec.physics_on(mesh_name)
              if physics.name in session.physics]
    return domain.mesh, min(orders, default=2)


def _built_counts(session, estimates) -> tuple:
    """({mesh: cells}, {mesh: window cells}) of a level: the estimates' counts, the built elements on triangle /
    tetrahedron meshes (their estimate is a size-field integral)."""
    cells, window = {}, {}
    for name, estimate in estimates.items():
        domain = session.domains.get(name) if session is not None else None
        if domain is not None and domain.grid_kind != TENSOR_MESH:
            cells[name] = int(domain.mesh.n_elements)
            window[name] = int(np.count_nonzero(domain.window_elements()))
        else:
            cells[name], window[name] = int(estimate.n_cells), window_cells(estimate)
    return cells, window


def _memory_problem(spec, memory):
    """Text when the estimate exceeds the GPU budget (gpu backend with a budget set) or the available host RAM (cpu
    backend: device arrays included, meshing.backend_memory), else '' (always with solver_defaults.memory_check
    'warning': the next level's build warns and the runtime guards decide)."""
    if memory_check_level(spec) != 'error':
        return ''
    budget = gpu_memory.budget_bytes()
    memory = backend_memory(spec, memory)
    if solver_backend(spec) == 'gpu' and budget is not None and memory.device_peak > budget:
        return (f'its GPU estimate {gpu_memory.format_bytes(memory.device_peak)} exceeds the budget '
                f'{gpu_memory.format_bytes(budget)}')
    available = host_memory.available_bytes()
    if available is not None and memory.host > available:
        return (f'its host estimate {gpu_memory.format_bytes(memory.host)} exceeds the available RAM '
                f'{gpu_memory.format_bytes(available)}')
    return ''


# ---- error indicator ----
def mesh_indicator(session, spec, mesh_name, estimate, registry, emit, totals=None):
    """eta^2 of one mesh, tensor: parts (n_axes, *window shape) (2 axes, 3 in 3D), triangles / tetrahedra: per element
    (n_elements,) of the built mesh; per physics on it its solver's error_indicator() (optional hook, same layout; the
    only source on element meshes) or the interpolation indicator of its PhysicsType.indicator_fields (() = the primary
    output field), each physics scaled to a unit total; a physics that gives none is skipped (warning). totals (a
    dict): the raw sum per (mesh, physics) before the scaling (the convergence rows' indicator_total)."""
    if estimate.kind in (TRIANGLE_MESH, TETRAHEDRON_MESH):
        widths, shape = None, (session.domains[mesh_name].mesh.n_elements,)
    else:
        widths = window_widths(estimate)
        shape = (len(widths),) + tuple(axis_widths.size for axis_widths in widths)
    parts = np.zeros(shape)
    for physics_spec in spec.physics_on(mesh_name):
        solver = session.physics.get(physics_spec.name)
        if solver is None:
            continue
        try:
            own = _physics_indicator(session, solver, physics_spec, registry, estimate, widths, shape)
        except Exception as exc:   # one physics without an indicator must not stop the refinement
            if gpu_memory.is_out_of_memory(exc):
                raise
            emit(LogEvent('warning', f"mesh refinement: no error indicator of '{physics_spec.name}' "
                                     f'({_failure_message(exc)}); it does not steer the refinement'))
            continue
        weight = float(own.sum())
        if totals is not None:
            totals[(mesh_name, physics_spec.name)] = weight
        if math.isfinite(weight) and weight > 0.0:
            parts += own / weight
    return parts


def _physics_indicator(session, solver, physics_spec, registry, estimate, widths, shape):
    """eta^2 of one physics in the mesh_indicator layout `shape` (widths None on triangles)."""
    if isinstance(solver, ErrorIndicatorSolver):
        own = np.asarray(to_host(solver.error_indicator()), dtype=np.float64)
        if own.shape != shape:
            raise ValueError(f'error_indicator() has shape {own.shape}, expected {shape}')
        return np.nan_to_num(own, nan=0.0, posinf=0.0, neginf=0.0)
    if widths is None:
        raise ValueError('it has no error indicator on element meshes')
    renderer = session.renderer(physics_spec.name)
    names = registry.physics_type(physics_spec.type).indicator_fields
    if not names:
        primary = primary_field_info(renderer.field_infos.values())
        if primary is None:
            raise ValueError('it has no output field')
        names = (primary.name,)
    own = np.zeros(shape)
    for component in names:
        if component in renderer.field_infos:
            values = renderer.physical_field(component)
        else:   # a state field: full grid -> window
            sides = estimate.npml_sides
            state = to_host(solver.state()[component])
            values = np.asarray(state)[tuple(
                slice(sides.get(f'{axis}_lo', 0), size - sides.get(f'{axis}_hi', 0))
                for axis, size in zip('xyz', state.shape))]
        values = np.asarray(values, dtype=np.float64)
        if values.shape != shape[1:]:
            raise ValueError(f'field {component} has shape {values.shape}, the mesh window {shape[1:]}')
        own += interpolation_indicator(relative_field(values), widths)
    return own


# ---- S matrices (StudySpec.adaptation delta_s) ----
def scattering_matrices(session) -> dict:
    """{(physics, frequency [Hz]): (labels, s (n, n) complex)} of every solver_hooks.ScatteringSolver of a level's
    session ({} without S matrices)."""
    matrices = {}
    for name, solver in session.physics.items():
        if isinstance(solver, ScatteringSolver):
            for result in solver.scattering_results():
                matrices[(name, float(result.frequency))] = (tuple(result.labels),
                                                             np.asarray(result.s, dtype=np.complex128))
    return matrices


def max_delta_s(previous, current):
    """Largest |S_ij(current) - S_ij(previous)| over the (physics, frequency) keys of both levels (frequencies matched
    to 1e-9 relative); inf when the port labels differ, NaN when a matched S matrix is not finite, None without a
    common key."""
    largest = None
    for (name, frequency), (labels, s) in current.items():
        match = next((value for (other_name, other_frequency), value in previous.items()
                      if other_name == name and abs(other_frequency - frequency) <= 1e-9 * abs(frequency)), None)
        if match is None:
            continue
        if match[0] != labels or match[1].shape != s.shape:
            return math.inf
        change = float(np.max(np.abs(s - match[1]))) if s.size else 0.0
        if math.isnan(change):   # Python max() would drop a NaN that is not its first argument
            return math.nan
        largest = change if largest is None else max(largest, change)
    return largest


# ---- stop rule and report (pure) ----
def relative_change(previous, current) -> float:
    """|current - previous| / |current| (0 when both are 0, inf when only current is 0; NaN propagates)."""
    difference = abs(current - previous)
    if current == 0.0:
        return 0.0 if difference == 0.0 else math.inf
    return difference / abs(current)


def level_stop(values, tolerance, level, max_levels, delta_s_values=(), delta_s_tolerance=None):
    """(stop reason or None, message) after `level` from the target values of every level so far (None: no target):
    converged when |v_k - v_k-1| <= tolerance |v_k| and, with delta_s_tolerance, the last of delta_s_values (max |delta
    S| to the level before, None at level 0) <= it (every given criterion); not_finite, max_levels at the last level."""
    reached, texts = [], []
    if values is not None:
        value = values[-1]
        if not math.isfinite(value):
            return 'not_finite', f'the target value is {value} at level {level}; refinement stopped'
        change = relative_change(values[-2], value) if len(values) > 1 else None
        reached.append(change is not None and abs(value - values[-2]) <= tolerance * abs(value))
        if change is not None:
            texts.append(f'relative change {change:.3g} (tolerance {tolerance:.3g})')
    if delta_s_tolerance is not None:
        delta = delta_s_values[-1] if delta_s_values else None
        if level > 0 and delta is not None and math.isnan(delta):
            return 'not_finite', f'an S matrix is not finite at level {level} or the level before; refinement stopped'
        if level > 0 and (delta is None or not math.isfinite(delta)):
            return 'not_finite', (f'no S-matrix change at level {level} (frequencies or ports differ between levels); '
                                  'refinement stopped')
        reached.append(delta is not None and delta <= delta_s_tolerance)
        if delta is not None:
            texts.append(f'max |delta S| {delta:.3g} (delta_s {delta_s_tolerance:.3g})')
    detail = ', '.join(texts)
    if reached and all(reached):
        return 'converged', f'converged at level {level}: {detail}'
    if level >= max_levels:
        last = f' (last: {detail})' if detail else ''
        return 'max_levels', (f'not converged after {max_levels} refinement level{"s" if max_levels != 1 else ""}'
                              f'{last}')
    return None, ''


def next_level_stop(current_cells, planned_cells, max_cells, memory_problem=''):
    """(stop reason or None, message) of a planned next level: no_refinement when it does not grow, max_cells above
    the cap, memory when memory_problem names one."""
    if planned_cells <= current_cells:
        return 'no_refinement', (f'the next level would not add cells ({planned_cells:,} vs {current_cells:,}); '
                                 'refinement stopped, not converged')
    if max_cells is not None and planned_cells > max_cells:
        return 'max_cells', (f'the next level ({planned_cells:,} cells) would exceed max_cells {max_cells:,}; not '
                             'converged')
    if memory_problem:
        return 'memory', f'the next level ({planned_cells:,} cells) does not fit: {memory_problem}; not converged'
    return None, ''


def richardson(cells, values, dimensions=2):
    """(record, '') of v = v_inf + C N^(-q) through three levels (cells N growing, finite values): order_cells q,
    order q x dimensions (in cell size), extrapolated v_inf, error_estimate |v_3 - v_inf| (+ relative), coefficient C;
    (None, reason) when the changes alternate in sign or do not shrink."""
    cells = [float(count) for count in cells]
    values = [float(value) for value in values]
    if len(cells) != 3 or not 0.0 < cells[0] < cells[1] < cells[2] or not all(map(math.isfinite, values)):
        return None, 'needs three levels with growing cell counts and finite values'
    first, second = values[1] - values[0], values[2] - values[1]
    record = {'cells': cells, 'values': values, 'dimensions': int(dimensions)}
    if second == 0.0:
        record.update(order_cells=None, order=None, extrapolated=values[2], error_estimate=0.0,
                      relative_error_estimate=0.0, coefficient=0.0)
        return record, ''
    if first == 0.0 or (first > 0.0) != (second > 0.0):
        return None, 'the changes between the last three levels alternate in sign (not in the asymptotic range)'
    a, b = cells[1] / cells[0], cells[2] / cells[0]
    ratio = first / second

    def change_ratio(order):
        return (1.0 - a ** -order) / (a ** -order - b ** -order)

    if ratio <= math.log(a) / math.log(b / a):
        return None, 'the change does not shrink with the cell count (order <= 0)'
    low, high = 0.0, 1.0
    while change_ratio(high) < ratio and high < _RICHARDSON_MAX_ORDER:
        high *= 2.0
    if change_ratio(high) < ratio:
        return None, f'the fitted order in cells exceeds {_RICHARDSON_MAX_ORDER:g}'
    for _ in range(_RICHARDSON_BISECTIONS):
        middle = 0.5 * (low + high)
        if change_ratio(middle) < ratio:
            low = middle
        else:
            high = middle
        if high - low <= 1e-14 * high:
            break
    order = 0.5 * (low + high)
    scale = second / (b ** -order - a ** -order)        # v = v_inf + scale (N / N_1)^-q
    extrapolated = values[2] - scale * b ** -order
    error = abs(values[2] - extrapolated)
    log_coefficient = math.log(abs(scale)) + order * math.log(cells[0])
    record.update(order_cells=order, order=order * dimensions, extrapolated=extrapolated, error_estimate=error,
                  relative_error_estimate=error / abs(extrapolated) if extrapolated != 0.0 else math.inf,
                  coefficient=math.copysign(math.exp(log_coefficient) if log_coefficient < 700.0 else math.inf, scale))
    return record, ''


def cells_for_error(record, relative_error) -> float:
    """Cell count N at which a richardson() record's |C| N^(-q) reaches relative_error x |v_inf| (inf without an
    order)."""
    order = record.get('order_cells')
    if not order or record['extrapolated'] == 0.0 or record['coefficient'] == 0.0:
        return math.inf
    log_cells = (math.log(abs(record['coefficient'])) - math.log(relative_error * abs(record['extrapolated']))) / order
    return math.exp(min(log_cells, 700.0))


def convergence_report(adaptation, setup, levels, stop_reason, message, last_spec) -> dict:
    """summary 'convergence' / convergence.json: settings, levels, Richardson over the last three completed levels,
    converged, stop_reason, message and the last level's refined MeshSpecs (JSON)."""
    usable = [record for record in levels if record['status'] == 'completed' and math.isfinite(record['value'])]
    fit, note = richardson([record['refined_cells'] for record in usable[-3:]],
                           [record['value'] for record in usable[-3:]], setup.dimensions)
    if fit is not None:
        fit['levels'] = [record['level'] for record in usable[-3:]]
    mesh_dicts = last_spec.to_dict()['meshes']
    if fit is not None and fit['order_cells'] is not None:
        message = (f"{message}; Richardson: {fit['extrapolated']:.8g} +- {fit['error_estimate']:.3g} (order "
                   f"{fit['order_cells']:.3g} in cells)")
    return {'target': adaptation.target, 'method': adaptation.method, 'tolerance': float(adaptation.tolerance),
            'max_levels': int(adaptation.max_levels), 'growth': float(adaptation.growth),
            'max_cells': adaptation.max_cells, 'anisotropic': bool(adaptation.anisotropic), 'meshes': list(setup.meshes),
            'delta_s': None if adaptation.delta_s is None else float(adaptation.delta_s),
            'levels': levels, 'richardson': fit, 'richardson_note': note,
            'converged': stop_reason == 'converged', 'stop_reason': stop_reason, 'message': message,
            'adapted_meshes': [mesh for mesh in mesh_dicts if mesh.get('name') in setup.meshes]}
