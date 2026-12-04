"""Results routes of the web server: the result views of the current run (fields, feature curves, tables, sweep plots,
derived values / curves), session field images as binary arrays and the View in browser page (api export_html),
ported from the data side of gui.results* (session reads on the worker through app.worker_call, CPU data back)."""
import copy
import math
import os
import threading
import types

import numpy as np

from ..app_state.canvas_scene import display_grid
from ..app_state.result_pages import MODE_PAGE_ASK_BYTES, mode_shape_keys, page_path, page_target
from ..model.analytic import derived_curve_plots, numeric_table_columns, result_curves, split_key
from ..model.result_views import (curve_error_notes, derived_expression_text, derived_reference_check,
                                  evaluate_derived_values, feature_fetcher, operation_text, sweep_plots, sweep_xy)

ROUTE_PREFIX = '/api/results'
PAGE_PREFIX = '/page/'
FIELD_MAX_PIXELS = 250_000          # Session.display_field default (field_access.DISPLAY_MAX_PIXELS)
_CURVE_KINDS = ('timeseries', 'flux_spectrum', 'far_field', 'line_profile', 'xy', 'table')   # result_curves kinds
_VIEW_GROUPS = {'timeseries': 'Probes', 'flux_spectrum': 'Spectra', 'far_field': 'Far field', 'xy': 'Curves',
                'line_profile': 'Curves', 'table': 'Tables'}
_NO_BUILD = 'No results yet: build or compute the model first.'
_BUSY = 'A job is running: results are fetched when it has finished.'


def register(app):
    routes = _ResultsRoutes()
    app.route('GET', ROUTE_PREFIX, routes.get)
    app.route('POST', ROUTE_PREFIX, routes.post)
    app.route('GET', PAGE_PREFIX, routes.page)


# ---- worker-side reads (run inside app.worker_call; return CPU data only) ----
def _fetch_feature_result(session, physics, feature):
    return session.feature_result(physics, feature)


def _read_field(session, physics, component, plane, snapshot, max_pixels):
    if snapshot is None:
        return session.display_field(component, physics, max_pixels=max_pixels, plane=plane)
    from ..model.session import read_snapshot_field
    return read_snapshot_field(session, snapshot, f'{physics}.{component}', plane)


def _evaluate_derived(session, derived_specs, curves):
    """(session parameters, {name: (value, error text or None)}, derived_curve_plots) of the document's derived
    values and curves (copies); a failing value is NaN with its error (result_views.evaluate_derived_values)."""
    fetch = feature_fetcher(session)
    values = {name: (float(value), error)
              for name, (value, error) in evaluate_derived_values(session, derived_specs, curves, fetch).items()}
    parameters = {name: float(value) for name, value in session.parameters.items()}
    plots = derived_curve_plots(curves, fetch, session.parameters) if curves else []
    return parameters, values, plots


# ---- routes ----
class _ResultsRoutes:
    def __init__(self):
        self._pages = {}                      # page id -> written html path (served at /page/<id>)
        self._page_ids = {}                   # path -> page id (a rewritten page keeps its id)
        self._pages_lock = threading.Lock()

    def get(self, app, req):
        path = req.path.rstrip('/')
        handlers = {ROUTE_PREFIX: self._views, f'{ROUTE_PREFIX}/curves': self._curves,
                    f'{ROUTE_PREFIX}/sweep': self._sweep, f'{ROUTE_PREFIX}/field': self._field,
                    f'{ROUTE_PREFIX}/derived': self._derived}
        if path not in handlers:
            raise KeyError(f'unknown results route {req.path} (GET: {", ".join(sorted(handlers))})')
        return handlers[path](app, req)

    def post(self, app, req):
        path = req.path.rstrip('/')
        if path != f'{ROUTE_PREFIX}/export_html':
            raise KeyError(f'unknown results route {req.path} (POST: {ROUTE_PREFIX}/export_html)')
        return self._export_html(app, req)

    def page(self, app, req):
        page_id = req.path[len(PAGE_PREFIX):].strip('/')
        with self._pages_lock:
            path = self._pages.get(page_id)
        if path is None:
            raise KeyError(f'no page {page_id!r}: open it again with View in browser')
        with open(path, 'rb') as handle:
            return 'text/html; charset=utf-8', handle.read()

    # ---- GET /api/results ----
    def _views(self, app, req):
        """Every result view of the current run: fields (+ cut planes, snapshots), feature curves and tables by
        group, sweep plots, derived values / curves, page targets; available False + message without a session."""
        state = _bridge_snapshot(app)
        build, study, spec = state.last_build_summary, state.last_study_summary, state.results_spec
        with app.doc_lock:
            document = app.document
            current = document.results_current(spec)
            derived_names = [derived.name for derived in document.spec.derived_values]
            derived_curve_names = [curve.name for curve in document.spec.derived_curves]
        reply = {'available': build is not None and spec is not None, 'busy': bool(state.busy),
                 'finished': study is not None, 'out_of_date': spec is not None and not current,
                 'derived_values': derived_names, 'derived_curves': derived_curve_names}
        if not reply['available']:
            reply['message'] = _lost_reason(study) or _NO_BUILD
            reply['sweep'] = _sweep_entries(study)   # a sweep whose last value failed still has its table
            return reply
        reply['physics'] = [{'name': name, 'label': label} for name, label in build.physics]
        reply['fields'] = [{'physics': physics, 'name': info.name, 'label': info.label, 'unit': info.unit,
                            'signed': info.signed, 'cmap': info.cmap, 'primary': info.primary}
                           for physics, info in build.fields]
        reply['planes'] = ({axis: [float(value) for value in getattr(build, f'{axis}_centers', ()) or ()]
                            for axis in 'xyz'} if getattr(build, 'z_centers', ()) else None)
        results = []
        for physics, feature, kind in build.feature_results:
            if kind == 'mode_shapes':     # no panel view: View in browser animates it
                continue
            results.append({'key': f'{physics}.{feature}', 'kind': kind,
                            'group': _VIEW_GROUPS.get(kind, 'Other'), 'curves': kind in _CURVE_KINDS})
        reply['results'] = results
        reply['snapshots'] = None if study is None else {
            'times': [float(time) for time in study.get('snapshot_times') or []],
            'labels': list(study.get('snapshot_labels') or []), 'live': study.get('live_snapshot'),
            'stored_fields': list(study.get('stored_fields') or []),
            'stored_cuts': [[axis, float(position)] for axis, position in study.get('stored_cuts') or []],
            'solutions': [list(names) for names in study.get('snapshot_solutions') or []]}
        reply['sweep'] = _sweep_entries(study)
        reply['derived_series'] = bool((study or {}).get('derived_series'))
        reply['page_targets'] = _page_targets(build) if study is not None else []
        reply['message'] = _summary_text(build, study)
        return reply

    # ---- GET /api/results/curves?key=physics.feature ----
    def _curves(self, app, req):
        """result_curves of one feature result: plots with x / y as stored arrays; a table also its columns / rows."""
        key = _query(req, 'key')
        if key is None:
            raise ValueError("GET /api/results/curves needs key='physics.feature'")
        physics, feature = split_key(key)
        refusal = _session_refusal(_bridge_snapshot(app))
        if refusal:
            return refusal
        result = app.worker_call(_fetch_feature_result, physics, feature)
        if not isinstance(result, dict):
            raise TypeError(f'{key}: feature result is a {type(result).__name__}, not a result dict')
        kind = result.get('kind')
        reply = {'available': True, 'key': key, 'kind': kind,
                 'plots': [_xy_json(app, name or key, xy) for name, xy in result_curves(result).items()]}
        if kind == 'table':
            reply['table'] = {'columns': [str(column) for column in result.get('columns') or []],
                              'rows': [[_cell(value) for value in row] for row in result.get('rows') or []],
                              'numeric_columns': list(numeric_table_columns(result))}
        return reply

    # ---- GET /api/results/sweep?index=i ----
    def _sweep(self, app, req):
        """Plot of one sweep_quantities entry (index into the /api/results 'sweep' list) as the Sweep tab draws it
        (model.result_views.sweep_xy, without the Qt overlays); host data of the study summary, no worker call."""
        study = _bridge_snapshot(app).last_study_summary
        sweep = (study or {}).get('sweep')
        if not sweep:
            return {'available': False, 'message': 'No sweep in the last study.'}
        plots = sweep_plots(sweep)
        index = _int_query(req, 'index')
        if index is None or not 0 <= index < len(plots):
            raise ValueError(f'sweep index must be 0..{len(plots) - 1}, got {_query(req, "index")!r}')
        label, quantity = plots[index]
        xy, _value_results = sweep_xy(sweep, *quantity)
        if xy is None:
            return {'available': False, 'message': f'{label}: no value has a curve'}
        return {'available': True, 'label': label, 'plot': _xy_json(app, label, xy)}

    # ---- GET /api/results/field?physics=&component=&plane=&snapshot=&unfold= ----
    def _field(self, app, req):
        """One field image of the session state (display_field) or of snapshot `snapshot` (0-based); 3D plane
        'axis:position' or 'axis' (the middle cell centre); unfold=1 mirrors it over the mirror faces. Values are a
        float32 [u, v] array (u = first plane axis, v up), non-uniform cells resampled to a uniform grid."""
        physics, component = _query(req, 'physics'), _query(req, 'component')
        if not physics or not component:
            raise ValueError('GET /api/results/field needs physics= and component=')
        state = _bridge_snapshot(app)
        refusal = _session_refusal(state)
        if refusal:
            return refusal
        plane = _plane_query(_query(req, 'plane'), state.last_build_summary)
        snapshot = _int_query(req, 'snapshot')
        if snapshot is not None:
            times = (state.last_study_summary or {}).get('snapshot_times') or []
            if not 0 <= snapshot < len(times):
                return {'available': False, 'message': f'No snapshot {snapshot + 1}: the run has {len(times)}.'}
        max_pixels = _int_query(req, 'max_pixels') or FIELD_MAX_PIXELS
        field = app.worker_call(_read_field, physics, component, plane, snapshot, max_pixels)
        note = ''
        if _query(req, 'unfold') in ('1', 'true'):
            from ..core.mirror import unfold_faces, unfold_field
            try:
                field = unfold_field(field, unfold_faces(state.results_spec, field.physics))
            except ValueError as exc:   # a field of unknown parity: shown folded, said so
                note = f'Not unfolded: {exc}'
        values, extent, native = display_grid(field)
        values, resampled = np.ascontiguousarray(values), native is not None
        info = field.info
        return {'available': True, 'physics': field.physics, 'component': field.component,
                'array_id': app.store_array(values), 'shape': list(values.shape), 'dtype': values.dtype.name,
                'extent': [float(value) for value in extent], 'axes': list(field.axes),
                'unit': info.unit, 'label': info.label, 'signed': info.signed, 'cmap': info.cmap,
                'levels': _levels(values if native is None else native.values, info.signed),   # every native cell
                'time': float(field.time), 'time_label': field.time_label,
                'plane': None if field.plane is None else [field.plane[0], float(field.plane[1])],
                'mesh': field.mesh, 'native_shape': None if field.native_shape is None else list(field.native_shape),
                'resampled': resampled, 'snapshot': snapshot, 'note': note}

    # ---- GET /api/results/derived ----
    def _derived(self, app, req):
        """The document's derived values (evaluated now on the worker from its current definitions, references over
        the session parameters) and derived curves, plus the last run's derived_series plot."""
        state = _bridge_snapshot(app)
        with app.doc_lock:
            derived_specs = copy.deepcopy(app.document.spec.derived_values)
            curves = copy.deepcopy(app.document.spec.derived_curves)
        series = (state.last_study_summary or {}).get('derived_series')
        reply = {'available': True, 'series_plot': None if not series else _xy_json(
            app, 'Derived values along the study', series)}
        refusal = _session_refusal(state)
        if refusal:
            reply.update(refusal)
            reply['rows'] = [_derived_row(derived, None, None) for derived in derived_specs]
            reply['curves'] = []
            return reply
        if not derived_specs and not curves:
            reply.update(rows=[], curves=[])
            return reply
        parameters, values, plots = app.worker_call(_evaluate_derived, derived_specs, curves)
        reply['rows'] = [_derived_row(derived, values.get(derived.name), parameters) for derived in derived_specs]
        tolerances = {curve.name: curve.tolerance for curve in curves}
        reply['curves'] = [{'plot': name, 'xy': None if xy is None else _xy_json(app, name, xy),
                            'errors': {str(curve): str(text) for curve, text in errors.items()},
                            'notes': curve_error_notes(xy, tolerances)}
                           for name, xy, errors in plots]
        return reply

    # ---- POST /api/results/export_html {what | field, path?, physics?, fields?} ----
    def _export_html(self, app, req):
        """Write the View in browser page (api.export_session_html on the worker, as MainWindow._view_in_browser) and
        serve it at /page/<id>; a mode page past MODE_PAGE_ASK_BYTES comes back unwritten with its group sizes
        (too_large) unless `fields` names the groups to keep."""
        body = req.json or {}
        state = _bridge_snapshot(app)
        if state.busy:
            return {'available': False, 'message': 'Nothing to view in the browser while a job runs: wait until it '
                                                   'finishes.'}
        spec, build, study = state.results_spec, state.last_build_summary, state.last_study_summary
        if spec is None or build is None or study is None:
            return {'available': False, 'message': (_lost_reason(study) or 'Nothing to view in the browser: compute '
                                                    'first, then show a field.')}
        field_key = body.get('field')
        what = body.get('what') or (page_target(build.feature_results, *split_key(field_key, 'physics.component'))
                                    if field_key else None)
        if not what:
            raise ValueError("export_html needs what='physics.component' | 'physics.feature' or field=")
        mode_keys = set(mode_shape_keys(build.feature_results))
        fields = body.get('fields')
        size_cap = MODE_PAGE_ASK_BYTES if what in mode_keys and fields is None else None
        with app.doc_lock:
            model_file = app.document.path
        path = os.path.abspath(body.get('path') or page_path(model_file, what))
        # the server may keep the job log as (clock, level, message) entries; the page then shows it
        with app.doc_lock:   # server.py: app.job_log, copied under the lock
            log_entries = list(app.job_log)
        physics = body.get('physics')

        def export(session):
            from ..api import export_session_html
            from ..viz.mode_player import ModePageTooLarge
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                return export_session_html(path, what, spec, session, build, study, log_entries, model_file,
                                           physics=physics, fields=fields, max_bytes=size_cap)
            except ModePageTooLarge as too_large:   # nothing written: the browser chooses the groups
                return {'sizes': {str(name): int(size) for name, size in too_large.sizes.items()},
                        'max_bytes': int(too_large.max_bytes)}
        written = app.worker_call(export)
        if isinstance(written, dict):
            return {'available': True, 'too_large': True, 'what': what, **written}
        with self._pages_lock:
            page_id = self._page_ids.get(written)
            if page_id is None:
                page_id = str(len(self._pages) + 1)
                self._page_ids[written], self._pages[page_id] = page_id, written
        return {'available': True, 'too_large': False, 'what': what, 'path': written, 'page_id': page_id,
                'url': f'{PAGE_PREFIX}{page_id}'}


# ---- helpers ----
def _bridge_snapshot(app):
    """results_spec, last_build_summary, last_study_summary and busy of app.bridge_state read together under doc_lock
    (the pump changes them under it): one consistent view of the last job's results."""
    with app.doc_lock:
        state = app.bridge_state
        return types.SimpleNamespace(results_spec=state.results_spec, last_build_summary=state.last_build_summary,
                                     last_study_summary=state.last_study_summary, busy=bool(state.busy))


def _session_refusal(state):
    """{available False, message} when no session can be read (none, lost, or a job running), else None; state: a
    _bridge_snapshot."""
    if state.results_spec is None or state.last_build_summary is None:
        return {'available': False, 'message': _lost_reason(state.last_study_summary) or _NO_BUILD}
    if state.busy:
        return {'available': False, 'message': _BUSY}
    return None


def _lost_reason(study):
    """Why a finished run left no session (gui.results._on_study_finished), '' otherwise."""
    if not study or study.get('session_live', True):
        return ''
    if study.get('convergence'):
        return 'The last mesh refinement level failed: only the convergence table is available.'
    return 'The last sweep value failed: only the sweep table is available.'


def _summary_text(build, study):
    text = f'Built: {build.n_cells} cells, {len(build.fields)} fields, {len(build.feature_results)} feature results'
    if study is not None:
        wall = study.get('wall_time')
        text += f"; study {study.get('status', 'finished')}" + (
            f' in {float(wall):.3g} s' if isinstance(wall, (int, float)) and math.isfinite(wall) else '')
    return text


def _query(req, name):
    value = (req.query or {}).get(name)
    if isinstance(value, (list, tuple)):
        value = value[-1] if value else None
    return None if value in (None, '') else str(value)


def _int_query(req, name):
    text = _query(req, name)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        raise ValueError(f'{name} must be an integer, got {text!r}') from None


def _plane_query(text, build):
    """(axis, position) of 'axis:position' or 'axis' (its middle window cell centre); None for none (2D: required,
    3D: the mid-height z cut)."""
    if text is None:
        return None
    axis, _, position = text.partition(':')
    if axis not in ('x', 'y', 'z'):
        raise ValueError(f"plane must be 'x' | 'y' | 'z'[:position in m], got {text!r}")
    if position:
        return axis, float(position)
    centres = list(getattr(build, f'{axis}_centers', ()) or ())
    if not centres:
        raise ValueError(f'plane {axis!r}: the built model has no {axis} cut planes (a 2D model takes none)')
    return axis, float(centres[len(centres) // 2])


def _xy_json(app, name, xy, sort=False):
    """{name, x_label, x_unit, y_label, log_x, log_y, series: [{name, unit, x, y}]} of an analytic xy dict (x / y:
    store_array ids of float64 arrays; series on the shared x share its id). sort: each series sorted by its x (the
    Sweep tab's curve_xy rule)."""
    shared_x = np.asarray(xy['x'], dtype=np.float64)
    shared_id = None if sort else app.store_array(shared_x)
    series_x = xy.get('series_x') or {}
    units = xy.get('series_units') or {}
    series = []
    for series_name, values in xy['series'].items():
        y = np.asarray(values, dtype=np.float64)
        own_x = series_name in series_x
        x = np.asarray(series_x[series_name], dtype=np.float64) if own_x else shared_x
        if sort:
            order = np.argsort(x, kind='stable')
            x_id, y = app.store_array(x[order]), y[order]
        else:
            x_id = app.store_array(x) if own_x else shared_id
        series.append({'name': str(series_name), 'unit': str(units.get(series_name, '')), 'x': x_id,
                       'y': app.store_array(y), 'n': int(y.size)})
    return {'name': str(name), 'x_label': str(xy.get('x_label', '')), 'x_unit': str(xy.get('x_unit', '')),
            'y_label': str(xy.get('y_label', '')), 'log_x': bool(xy.get('log_x', False)),
            'log_y': bool(xy.get('log_y', False)), 'series': series}


def _cell(value):
    """JSON cell of a table result (numbers finite or None, text otherwise)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, complex):
        return f'{value:.6g}'
    return None if value is None else str(value)


def _sweep_entries(study):
    """[{kind, name, series, label}] of the Sweep tab plots (model.result_views.sweep_plots) of the study's sweep table
    ([] without one)."""
    return [{'kind': kind, 'name': str(name), 'series': str(series), 'label': label}
            for label, (kind, name, series) in sweep_plots((study or {}).get('sweep'))]


def _levels(values, signed):
    """[low, high] colour limits of the finite values (symmetric about 0 when signed), None when none is finite."""
    finite = values[np.isfinite(values)]
    if not finite.size:
        return None
    low, high = float(finite.min()), float(finite.max())
    if signed:
        bound = max(abs(low), abs(high))
        return [-bound, bound]
    return [low, high]


def _derived_row(derived, evaluated, parameters):
    """One Derived values row (the numbers of gui.results._derived_rows, model.result_views rules): value / error of
    this evaluation (None: not evaluated), reference over the session parameters (None: no session), relative error
    and the self-test verdict against tolerance."""
    value, error = (math.nan, 'not evaluated: no session') if evaluated is None else evaluated
    reference, reference_error, relative, verdict = derived_reference_check(derived, value, parameters)
    return {'name': derived.name, 'expression': derived_expression_text(derived), 'operation': operation_text(derived),
            'value': _finite(value), 'error': error, 'reference': _finite(reference),
            'reference_error': reference_error, 'relative_error': _finite(relative),
            'tolerance': None if derived.tolerance is None else float(derived.tolerance), 'verdict': verdict}


def _finite(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _page_targets_kinds(build):
    return [(f'{physics}.{feature}', kind) for physics, feature, kind in build.feature_results]


def _page_targets(build):
    """View in browser targets: every field 'physics.component', each mode_shapes and dft_fields result."""
    targets = [{'what': f'{physics}.{info.name}', 'kind': 'field', 'label': f'{physics}: {info.label}'}
               for physics, info in build.fields]
    targets += [{'what': key, 'kind': kind, 'label': key} for key, kind in _page_targets_kinds(build)
                if kind in ('mode_shapes', 'dft_fields')]
    return targets
