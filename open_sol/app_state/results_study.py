"""Convergence (mesh refinement levels, summary 'convergence') and Estimation (summary 'estimation') result views
(web.results_api): table rows, info and Richardson texts, the refinement level line, the plots as xy dicts, the adapted
meshes of the last level as estimates (the canvas' 'Show mesh'), and the 'Use fitted values' edit. numpy only."""
import copy
import math

import numpy as np

from ..core.constants import TENSOR_MESH
from ..model.result_views import curve_xy
from ..model.spec import ModelSpec
from .estimation import ESTIMATION_METHOD_LABELS
from .results_text import format_duration

CONVERGED_COLOR = '#205020'       # info line colour of a converged refinement / estimation
NOT_CONVERGED_COLOR = '#9a5b00'   # ... of one that stopped otherwise

# ---- Convergence ----
NO_CONVERGENCE = 'No mesh refinement in the last study (Study settings: Mesh refinement).'
CONVERGENCE_REFERENCE_SERIES = ('Richardson extrapolation', 'tolerance')   # grey dotted reference lines
CONVERGENCE_PLOT_TIP = 'The watched derived value, or the relative error estimates, versus the number of cells'
STOP_REASON_TEXTS = {'max_levels': 'maximum number of refinements reached', 'max_cells': 'maximum number of cells '
                     'reached', 'memory': 'the next level would not fit in memory', 'no_refinement': 'no further '
                     'refinement possible', 'not_finite': 'the watched value is not a finite number', 'cancelled':
                     'stopped', 'failed': 'a level failed'}
KEEP_MESH_TIP = ("Add the meshes of the last refinement level to the model as new meshes named '<mesh>_adapted' and "
                 'run the physics of each refined mesh on them, so later runs start from the adapted mesh.\n\n'
                 'The original meshes stay in the model, unused. Undo removes the new ones again.')
CONVERGENCE_TABLE_TIP = ('One row per mesh refinement level; level 0 is the run on the model meshes.\n\n'
                         '- Cells: every cell of the mesh, absorbing layers included (triangle meshes: elements)\n'
                         '- Relative change: change of the watched derived value from the previous level, relative '
                         'to its value; the refinement stops when it is within the tolerance')
CONVERGENCE_EMPTY = 'run a study with mesh refinement first'


def table_number(value, digits=6):
    """Table text of a number ('' for None, 'nan' / 'inf' as such, non-numbers as they are)."""
    if value is None:
        return ''
    try:
        return f'{float(value):.{digits}g}'
    except (TypeError, ValueError):
        return str(value)


def convergence_report(summary):
    """summary 'convergence' of a study (mesh refinement levels), None without one."""
    return (summary or {}).get('convergence') or None


def convergence_levels(report) -> list:
    return list((report or {}).get('levels') or [])


def last_level(report) -> int:
    """Number of the last refinement level (0 without levels)."""
    levels = convergence_levels(report)
    return int(levels[-1].get('level') or 0) if levels else 0


def results_level_text(report, mesh=None) -> str:
    """'mesh refinement level k' of results computed on a refined level's meshes (field titles, the canvas badge);
    '' when they are the model's meshes (no level > 0) or mesh (a field's: None = any) was not refined."""
    if not can_keep_adapted_meshes(report):
        return ''
    if mesh is not None and mesh not in {entry.get('name') for entry in report.get('adapted_meshes') or []}:
        return ''
    return f'mesh refinement level {last_level(report)}'


def can_keep_adapted_meshes(report) -> bool:
    """'Keep adapted mesh' enabled: a refined last level whose meshes the report holds."""
    return bool(report and last_level(report) > 0 and report.get('adapted_meshes'))


def cells_word(spec, mesh_name) -> str:
    """'Elements' for a triangle / tetrahedral mesh of spec, else 'Cells' (also for a mesh spec no longer has)."""
    try:
        kind = spec.mesh_by_name(mesh_name).kind
    except KeyError:
        kind = TENSOR_MESH
    return 'Cells' if kind == TENSOR_MESH else 'Elements'


def convergence_table(report, spec):
    """(headers, rows) of the Convergence table: one row per level (cells per mesh, the watched value and its relative
    change, the scattering-parameter change, the other derived values, study time, status); ([], []) without one."""
    if report is None:
        return [], []
    levels = convergence_levels(report)
    target = str(report.get('target', ''))
    delta_s = report.get('delta_s') is not None   # AdaptationSpec.delta_s: the scattering-parameter stop
    refined = set(report.get('meshes') or [])
    mesh_names = list(dict.fromkeys(name for record in levels for name in (record.get('cells') or {})))
    other_names = list(dict.fromkeys(name for record in levels for name in (record.get('derived') or {})
                                     if name != target))
    headers = ['Level', *(f"Mesh '{name}' {cells_word(spec, name).lower()}" + ('' if name in refined else ' (fixed)')
                          for name in mesh_names),
               *((target, 'Relative change') if target else ()),
               *(('Largest scattering-parameter change',) if delta_s else ()), *other_names, 'Study time', 'Status']
    rows = []
    for row, record in enumerate(levels):
        cells, derived = record.get('cells') or {}, record.get('derived') or {}
        rows.append([str(record.get('level', row)),
                     *(f'{int(cells[name]):,}' if cells.get(name) is not None else '' for name in mesh_names),
                     *((table_number(record.get('value'), 10), table_number(record.get('relative_change'), 3))
                       if target else ()),
                     *((table_number(record.get('delta_s'), 3),) if delta_s else ()),
                     *(table_number(derived.get(name)) for name in other_names),
                     format_duration(record.get('study_seconds')), str(record.get('status', ''))])
    return headers, rows


def convergence_info(report):
    """(info line, colour: CONVERGED_COLOR / NOT_CONVERGED_COLOR, '' without a report) above the Convergence table."""
    if report is None:
        return NO_CONVERGENCE, ''
    target = str(report.get('target', ''))
    refined = set(report.get('meshes') or [])
    method = {'adaptive': 'Adaptive', 'uniform': 'Uniform'}.get(report.get('method'), str(report.get('method')))
    meshes_text = ', '.join(f"'{name}'" for name in report.get('meshes') or [])
    watched = [f"{target} (tolerance {table_number(report.get('tolerance'), 3)})"] if target else []
    if report.get('delta_s') is not None:
        watched.append(f"the scattering parameters (largest change {table_number(report.get('delta_s'), 3)})")
    text = (f"{method} refinement of mesh{'es' if len(refined) > 1 else ''} {meshes_text} watching "
            f"{' and '.join(watched)}: {report.get('message', '')}")
    return text, CONVERGED_COLOR if report.get('converged') else NOT_CONVERGED_COLOR


def richardson_text(report) -> str:
    """Richardson extrapolation line below the Convergence table ('' without a report)."""
    if report is None:
        return ''
    fit = report.get('richardson')
    if fit and fit.get('order_cells') is not None:
        fit_levels = list(fit.get('levels') or [])
        levels_text = f' over levels {fit_levels[0]}–{fit_levels[-1]}' if fit_levels else ''
        return (f"Richardson extrapolation{levels_text}: {fit['extrapolated']:.10g} ± {fit['error_estimate']:.3g} "
                f"(relative {table_number(fit.get('relative_error_estimate'), 3)}); observed order "
                f"{table_number(fit.get('order'), 3)} in the cell size ({fit['order_cells']:.3g} in the cell count).")
    if fit:   # the last change was zero
        return f"Richardson extrapolation: the value stopped changing at {fit['extrapolated']:.10g}."
    return f"No Richardson extrapolation: {report.get('richardson_note') or 'it needs three levels'}."


def level_label_text(summary, spec) -> str:
    """Line above the result tabs naming the mesh refinement level (and its meshes) the results come from; '' without
    mesh refinement. spec: the results' spec (its mesh kinds name cells / elements)."""
    report = convergence_report(summary)
    levels = convergence_levels(report)
    if not report or not levels:
        return ''
    last = levels[-1]
    cells = '; '.join(f"mesh '{name}' {int(count):,} {cells_word(spec, name).lower()}"
                      for name, count in (last.get('cells') or {}).items() if count is not None)
    stop_reason = report.get('stop_reason', '')
    state = ('converged' if report.get('converged') else
             f"not converged ({STOP_REASON_TEXTS.get(stop_reason, stop_reason)})")
    if (summary or {}).get('session_live', True):
        shown = f"the results shown are those of level {last.get('level')}"
    else:
        shown = f"level {last.get('level')} was the last one computed, but its fields are gone (a later level failed)"
    return f'Mesh refinement {state}: {shown}, on {cells}. Every level: Convergence tab.'


def adapted_level_spec(spec, report):
    """Copy of the results' spec whose meshes are the last level's adapted ones (others unchanged) and the names of
    the adapted meshes; (None, []) when the results come from the model meshes (no level > 0)."""
    if not report or last_level(report) <= 0 or spec is None:
        return None, []
    adapted = ModelSpec.from_dict({'meshes': copy.deepcopy(list(report.get('adapted_meshes') or []))}).meshes
    by_name = {mesh_spec.name: mesh_spec for mesh_spec in adapted}
    level_spec = spec.copy()
    level_spec.meshes = [by_name.get(mesh_spec.name, mesh_spec) for mesh_spec in level_spec.meshes]
    return level_spec, list(by_name)


def adapted_mesh_estimates(spec, report, registry):
    """({mesh name: estimate}, level text) of the refined meshes the results were computed on when they are not the
    model's (last level > 0), for the canvas 'Show mesh'; ({}, '') otherwise or when not estimable."""
    from ..model.reference_parameters import model_parameters
    from ..model.meshing import MESH_ESTIMATE_ERRORS, estimate_mesh
    try:
        level_spec, names = adapted_level_spec(spec, report)
        if level_spec is None:
            return {}, ''
        parameters = model_parameters(level_spec)
        estimates = {name: estimate_mesh(level_spec, parameters, registry, name) for name in names}
    except MESH_ESTIMATE_ERRORS:
        return {}, ''
    return estimates, results_level_text(report)


def convergence_plots(report, spec) -> list:
    """[(name, xy)] of the Convergence view: the watched value (+ its Richardson extrapolation) and the relative error
    estimates (+ the tolerance) versus the cell count of the refined meshes, log axes; [] without levels."""
    levels = convergence_levels(report)
    if not levels:
        return []
    target = str(report.get('target', 'value'))
    cells = np.array([float(record.get('refined_cells') or record.get('n_cells') or np.nan) for record in levels])
    values = np.array([np.nan if record.get('value') is None else float(record['value']) for record in levels])
    refined = list(report.get('meshes') or [])
    word = 'Elements' if refined and all(cells_word(spec, name) == 'Elements' for name in refined) else 'Cells'
    x_label = f'{word} in the simulated region' + (' (refined meshes)' if len(refined) > 1 else '')
    fit = report.get('richardson') or {}
    extrapolated = float(fit['extrapolated']) if fit.get('order_cells') is not None else None
    value_curves = [(target, cells, values, '')]
    if extrapolated is not None:
        value_curves.append(('Richardson extrapolation', cells, np.full(cells.size, extrapolated), ''))
    changes = np.array([np.nan if record.get('relative_change') is None else float(record['relative_change'])
                        for record in levels])
    error_curves = [('relative change from the previous level', cells, changes)]
    if extrapolated:   # set and nonzero
        error_curves.append(('relative distance to the extrapolated value', cells,
                             np.abs(values - extrapolated) / abs(extrapolated)))
    error_curves.append(('tolerance', cells, np.full(cells.size, float(report.get('tolerance') or np.nan))))
    if report.get('delta_s') is not None:   # the scattering-parameter stop: its change and its threshold
        error_curves.append(('largest scattering-parameter change', cells,
                             np.array([np.nan if record.get('delta_s') is None else float(record['delta_s'])
                                       for record in levels])))
    with np.errstate(invalid='ignore'):   # log axis: zero (no change) and NaN are left out
        error_curves = [(name, x, np.where(y > 0.0, y, np.nan), '1') for name, x, y in error_curves]
    return [(f'{target} versus mesh size', curve_xy(value_curves, x_label, '1', target, log_x=True)),
            ('Relative error estimate', curve_xy(error_curves, x_label, '1', 'relative error', log_x=True,
                                                 log_y=True))]


def keep_adapted_mesh_text(names) -> str:
    """Message after 'Keep adapted mesh' kept names."""
    return (f"Adapted mesh kept in the model as {', '.join(names)}; the physics of the refined meshes now run on "
            'it.')


# ---- Estimation ----
NO_ESTIMATION = 'No parameter estimation in the last study (Study settings: Parameter estimation).'
ESTIMATION_STOP_REASON_TEXTS = {'converged': 'converged', 'max_evaluations': 'stopped at the maximum number of runs',
                                'not_finite': 'stopped: a run gave a misfit that is not finite',
                                'failed': 'stopped: a run failed', 'cancelled': 'stopped by the user'}
RUN_AXIS = 'Run of the search'
ESTIMATION_LINE_SERIES = ('lowest so far', 'fitted value')   # drawn as lines; every other history series with points
PARAMETER_COLUMNS = ('Parameter', 'Fitted', 'Standard error', 'Relative error', 'Start', 'Lower bound', 'Upper bound',
                     'Own share')
DATA_COLUMNS = ('Measured data', 'Measured', 'Model', 'Sigma', 'Residual / sigma')
PARAMETERS_TABLE_TIP = ('Fitted value of each estimated parameter (the best run) with its standard error: one '
                        'standard deviation from the curvature of the misfit at the fit.\n\n'
                        'With an uncertainty given for every measured value and curve, the standard errors follow '
                        'from them; otherwise they are scaled by the scatter of the residuals.\n\n'
                        'Own share: the part of the effect of a parameter on the compared values that the other '
                        'parameters cannot copy. 1: nothing else acts like it. Close to 0: another value of it, '
                        'together with other values of the rest, fits as well, so fix one of them or add data of '
                        'another kind.')
DATA_TABLE_TIP = ('Measured values: measured, computed at the fitted parameters, the uncertainty and (model - '
                  'measured) / sigma.\n\n'
                  'Measured curves: the number of samples and the RMS and largest |residual / sigma| over them.')
USE_FITTED_TIP = ('Write the fitted values into the Parameters node (one undoable edit), so the model runs at them '
                  'from now on and a new estimation starts there.')
USE_FITTED_LABEL = 'Use fitted parameter values'
ESTIMATION_EMPTY = 'run a study with parameter estimation first'


def estimation_report(summary):
    """summary 'estimation' of a study, None without one."""
    return (summary or {}).get('estimation') or None


def estimation_plots(report) -> list:
    """[(name, xy)]: the misfit (and its lowest value so far, log y) and each parameter (and its fitted value) versus
    the run of the search; [] without a history."""
    history = (report or {}).get('history') or {}
    runs = np.asarray(history.get('evaluation') or [], dtype=np.float64)
    if runs.size == 0:
        return []
    cost = np.asarray(history.get('cost') or [], dtype=np.float64)
    if cost.size != runs.size:
        return []
    with np.errstate(invalid='ignore'):
        finite_cost = np.where(np.isfinite(cost), cost, np.nan)
        lowest = np.fmin.accumulate(finite_cost)
        positive = bool(np.all(finite_cost[np.isfinite(finite_cost)] > 0.0))
    plots = [('Misfit', curve_xy([('misfit', runs, finite_cost, '1'), ('lowest so far', runs, lowest, '1')],
                                 RUN_AXIS, '', 'misfit ½Σ(residual/σ)²', log_y=positive))]
    fitted = report.get('fitted') or {}
    for name, values in (history.get('parameters') or {}).items():
        values = np.asarray(values, dtype=np.float64)
        if values.size != runs.size:
            continue
        curves = [(name, runs, values, '')]
        if fitted.get(name) is not None:
            curves.append(('fitted value', runs, np.full(runs.size, float(fitted[name])), ''))
        plots.append((f'Parameter {name}', curve_xy(curves, RUN_AXIS, '', name)))
    return plots


def estimation_state_text(report):
    """('Least squares, converged: .... The results shown are those of the best run.', colour) of the info line;
    (NO_ESTIMATION, '') without a report."""
    if not report:
        return NO_ESTIMATION, ''
    method = ESTIMATION_METHOD_LABELS.get(report.get('method'), str(report.get('method'))).split(' (')[0]
    stop_reason = str(report.get('stop_reason', ''))
    shown = ('The results shown are those of the best run.' if report.get('live_is_best')
             else 'The results shown are those of the last run, not of the best one.')
    message = str(report.get('message', '')).rstrip('.')   # scipy's ends with one: no '..'
    text = f"{method}, {ESTIMATION_STOP_REASON_TEXTS.get(stop_reason, stop_reason)}: {message}. {shown}"
    return text, CONVERGED_COLOR if report.get('converged') else NOT_CONVERGED_COLOR


def estimation_statistics_text(report) -> str:
    """Misfit, best run, reduced chi-square, how the standard errors were scaled, the statistics note and the
    correlations of the parameter pairs ('' without a report)."""
    if not report:
        return ''
    parts = [f"misfit {table_number(report.get('cost'))} (start {table_number(report.get('cost_initial'))}), best run "
             f"{report.get('best_evaluation')} of {report.get('evaluations')} (at most {report.get('max_evaluations')})"]
    if report.get('reduced_chi_square') is not None:
        parts.append(f"reduced chi-square {table_number(report['reduced_chi_square'], 4)}")
    if report.get('standard_errors') is not None:
        parts.append('standard errors from the given uncertainties' if report.get('absolute_sigma')
                     else 'standard errors scaled by the residual scatter (not every uncertainty is given)')
    if report.get('statistics_note'):
        parts.append(('' if report.get('standard_errors') else 'no standard errors: ') + report['statistics_note'])
    names = list(report.get('parameters') or [])
    correlation = report.get('correlation')
    if correlation and len(names) > 1:
        pairs = [f'{names[row]}–{names[column]} {table_number(correlation[row][column], 3)}'
                 for row in range(len(names)) for column in range(row + 1, len(names))]
        parts.append('correlation ' + ', '.join(pairs))
    return '; '.join(parts) + '.'


def estimation_parameter_rows(report) -> list:
    """PARAMETER_COLUMNS rows: fitted value, standard and relative error, start, bounds and own share per parameter."""
    if not report:
        return []
    fitted, errors = report.get('fitted') or {}, report.get('standard_errors') or {}
    shares = report.get('own_shares') or {}
    rows = []
    for name in report.get('parameters') or []:
        value, error = fitted.get(name), errors.get(name)
        relative = (abs(float(error) / float(value)) if error is not None and value not in (None, 0.0)
                    and math.isfinite(float(value)) else None)
        rows.append([name, table_number(value, 8), table_number(error, 3), table_number(relative, 3),
                     table_number((report.get('initial') or {}).get(name)),
                     table_number((report.get('lower') or {}).get(name)) or 'none',
                     table_number((report.get('upper') or {}).get(name)) or 'none',
                     table_number(shares.get(name), 2)])
    return rows


def estimation_data_rows(report) -> list:
    """DATA_COLUMNS rows: one per measured value, then one per measured curve."""
    if not report:
        return []
    rows = [[target.get('derived', ''), table_number(target.get('measured')), table_number(target.get('model')),
             table_number(target.get('sigma'), 3), table_number(target.get('residual'), 3)]
            for target in report.get('targets') or []]
    rows += [[f"curve {curve.get('source', '')}", f"{curve.get('n_points', 0)} samples", '', '',
              f"RMS {table_number(curve.get('rms_residual'), 3)}, "
              f"largest {table_number(curve.get('max_abs_residual'), 3)}"]
             for curve in report.get('curves') or []]
    return rows


def use_fitted_values(document, report):
    """'Use fitted values': the model parameters set to the fitted values (one undoable 'parameters' edit). Returns
    the message (KeyError: a fitted parameter is gone; ValueError without fitted values)."""
    fitted = (report or {}).get('fitted') or {}
    if not fitted:
        raise ValueError('the last estimation has no fitted values')

    def apply(spec):
        for name, value in fitted.items():
            spec.parameter(name).expression = float(value)   # KeyError: the parameter is gone
    changed = document.mutate('parameters', apply, label=USE_FITTED_LABEL)
    values = ', '.join(f'{name} = {float(value):.8g}' for name, value in fitted.items())
    return (f'Parameters set to the fitted values: {values}' if changed
            else f'The parameters already hold the fitted values ({values}).')
