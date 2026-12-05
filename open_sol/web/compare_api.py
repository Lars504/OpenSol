"""Compare runs routes of the browser GUI (static/compare.js; every rule and text: app_state.run_compare): saved run
folders and 'This run' (the worker's last finished run, as Save run would write it) side by side, the first run the
reference. The run set lives in the browser (not in the model) and comes with every request as
runs = [{kind: 'folder', path} | {kind: 'session'}]. Saved runs are read lazily and cached per (folder, summary.json
modification time and size), at most RUNS_KEPT of them: summary.json first, model.json and each field / feature result
of results.npz only when a view asks for it (io.results_io.ResultsArchive), a few per run kept. 'This run' is read
once per finished run on the worker (api.run_pipeline.session_run_data) and dropped with the next one.

  GET  /api/compare                      {texts, session: {available, message}}: the view's fixed texts (section
                                         titles, tips, empty texts) and whether 'This run' can be added now
  POST /api/compare/runs {path, known}   {paths, added, problem, message}: the run folders a picked folder holds
                                         (itself, else every sub-folder holding a summary.json, by name), those not
                                         among `known` (the list's folder paths) and the text saying so; remembers
                                         the folder for the dialog (kind 'run')
  POST /api/compare/overview {runs}      {runs: [{label, kind, title, status, problem, info, path, color}],
                                         differences, solvers, cost, derived, curves: [{id, label}], fields: [{key,
                                         text, runs}]} (summaries and models only; color: the run's curve colour)
  POST /api/compare/view {runs, plot, compared?}   one curve choice of every run as a Results curve view payload
                                         (results_views.view_payload: series per run, each in its run's colour,
                                         compared data as there)
  POST /api/compare/export_curves {request, all, plot, path}   Export curve data of that view (.npz / .csv)
  POST /api/compare/field {runs, field}  {images: [image | {label, message}], levels, differences: [image + heading,
                                         text, note | {label, heading, message} | null (the reference)],
                                         diff_levels, caption, difference_caption, note}; image =
                                         {label, array_id, shape, dtype, extent, axes, title, resampled}: the run's
                                         field on uniform display cells (app_state.canvas_scene.display_grid), levels
                                         ONE colour scale over every run (results_field.field_color_levels: plain /
                                         symmetric + ticks), diff_levels one symmetric scale over every difference map
"""
import collections
import os
import threading
import zipfile
import zlib
from pathlib import Path

import numpy as np

from ..app_state.canvas_field import field_title
from ..app_state.canvas_scene import display_grid
from ..app_state.results_field import field_color_levels
from ..app_state.results_plots import EXPORT_ERRORS, SERIES_COLORS, curve_data_export
from ..app_state import run_compare
from ..model.expressions import error_message
from .results_views import ComparedFiles, View, view_payload

ROUTE_PREFIX = '/api/compare'
RUNS_KEPT = 16             # saved runs held (summary, model, lazily read fields / results), least recently used dropped
FIELDS_KEPT_PER_RUN = 2    # fields of one run held for the Fields section (host copies of results.npz arrays)
RESULTS_KEPT_PER_RUN = 8   # feature results of one run held for the Curves section
SESSION_LABEL = 'This run'
_TABLE_SUFFIXES = ('.npz', '.csv')
_SUMMARY_FILE = 'summary.json'
# expected failures reading a saved run's model.json / results.npz (missing, damaged, foreign): the run's problem
# text; anything else is a bug and fails the request
_READ_ERRORS = (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error)


def register(app):
    routes = _CompareRoutes(app)
    app.route('GET', ROUTE_PREFIX, routes.texts, exact=True)
    app.route('POST', ROUTE_PREFIX + '/runs', routes.runs, exact=True)
    app.route('POST', ROUTE_PREFIX + '/overview', routes.overview, exact=True)
    app.route('POST', ROUTE_PREFIX + '/view', routes.view, exact=True)
    app.route('POST', ROUTE_PREFIX + '/export_curves', routes.export_curves, exact=True)
    app.route('POST', ROUTE_PREFIX + '/field', routes.field, exact=True)
    if 'compare.js' not in app.static_scripts:
        app.static_scripts.append('compare.js')


# ---- runs ----
class _Run:
    """One compared run: label, summary (load_summary form) and lazy model, fields and feature results."""
    kind = 'folder'

    def __init__(self, label):
        self.label = label
        self.lock = threading.Lock()
        self._fields = collections.OrderedDict()
        self._results = collections.OrderedDict()

    def field(self, key):
        """FieldData of saved field `key` (None when the run has none), the last FIELDS_KEPT_PER_RUN kept."""
        with self.lock:
            if key in self._fields:
                self._fields.move_to_end(key)
                return self._fields[key]
            record = self._read_field(key)
            field = None if record is None else record.field_data()
            self._fields[key] = field
            while len(self._fields) > FIELDS_KEPT_PER_RUN:
                self._fields.popitem(last=False)
            return field

    def result(self, key):
        """Feature result dict `key` (None when the run has none), the last RESULTS_KEPT_PER_RUN kept."""
        with self.lock:
            if key in self._results:
                self._results.move_to_end(key)
                return self._results[key]
            result = self._read_result(key)
            self._results[key] = result
            while len(self._results) > RESULTS_KEPT_PER_RUN:
                self._results.popitem(last=False)
            return result


class _SavedRun(_Run):
    """A run folder: summary.json read at once, model.json and results.npz entries on first use."""

    def __init__(self, path, stamp):
        super().__init__(os.path.basename(os.path.normpath(path)) or path)
        from ..io.results_io import load_summary
        self.path, self.stamp = path, stamp
        self.summary = load_summary(path)
        self.files = self.summary.get('files') if isinstance(self.summary.get('files'), dict) else {}
        self._spec = None
        self._spec_read = False
        self._archive = None

    @property
    def spec(self):
        """The run's ModelSpec (model.json), None when it saved none."""
        with self.lock:
            if not self._spec_read:
                from ..io.model_io import load_model
                name = self.files.get('model')
                path = Path(self.path) / name if name else None
                self._spec = load_model(path) if path is not None and path.is_file() else None
                self._spec_read = True
            return self._spec

    def _archive_or_none(self):
        if self._archive is None:
            from ..io.results_io import ResultsArchive
            name = self.files.get('arrays')
            path = Path(self.path) / name if name else None
            if path is None or not path.is_file():
                return None
            try:
                self._archive = ResultsArchive(path)
            except KeyError as exc:   # an .npz without open_sol's metadata entry
                raise ValueError(f'{path} is not an open_sol results archive (no {exc} entry)') from exc
        return self._archive

    def _read_field(self, key):
        archive = self._archive_or_none()
        return None if archive is None or key not in archive.field_keys else archive.field(key)

    def _read_result(self, key):
        archive = self._archive_or_none()
        return None if archive is None or key not in archive.result_keys else archive.result(key)


class _SessionRun(_Run):
    """'This run': io.results_io.ResultsData of the worker's last finished run, held in memory."""
    kind = 'session'

    def __init__(self, data, inputs):
        super().__init__(SESSION_LABEL)
        from ..io.results_io import loaded_summary
        self.data, self.inputs = data, inputs
        self.summary = loaded_summary(data.summary)
        self.spec = data.spec

    def _read_field(self, key):
        return self.data.fields.get(key)

    def _read_result(self, key):
        return self.data.results.get(key)


class _Problem:
    """A run of the set that cannot be read: its label and why (shown in its column)."""
    summary = None
    spec = None

    def __init__(self, label, message):
        self.label, self.message = label, message

    def field(self, key):
        return None

    def result(self, key):
        return None


def _stamp(path):
    stat = os.stat(os.path.join(path, _SUMMARY_FILE))
    return stat.st_mtime_ns, stat.st_size


class _CompareRoutes:
    def __init__(self, app):
        self.app = app
        self._lock = threading.Lock()
        self._saved = collections.OrderedDict()   # path -> _SavedRun (least recently used first)
        self._session = None                      # _SessionRun of the bridge's last run
        self._session_lock = threading.Lock()     # one worker read of 'This run' at a time
        self._files = ComparedFiles()

    # ---- run resolution ----
    def _saved_run(self, path):
        path = os.path.abspath(str(path))
        stamp = _stamp(path)   # FileNotFoundError: not a run folder (any more)
        with self._lock:
            run = self._saved.get(path)
            if run is not None and run.stamp == stamp:
                self._saved.move_to_end(path)
                return run
        run = _SavedRun(path, stamp)   # outside the lock: a slow disk delays only this request
        with self._lock:
            self._saved[path] = run
            self._saved.move_to_end(path)
            while len(self._saved) > RUNS_KEPT:
                self._saved.popitem(last=False)
        return run

    def _session_state(self):
        """(bridge, refusal text or '') of 'This run'."""
        bridge = self.app.results_bridge()
        if bridge.busy:
            return bridge, 'A job is running: This run can be compared when it has finished.'
        if bridge.results_spec is None or bridge.last_study_summary is None:
            return bridge, 'No finished run in this window: compute the model first.'
        return bridge, ''

    def _session_run(self):
        """_SessionRun of the worker's last finished run (read once per run on the worker), or a _Problem."""
        from .server import WorkerCallError
        bridge, refusal = self._session_state()
        if refusal:
            return _Problem(SESSION_LABEL, refusal)
        inputs = (bridge.results_spec, bridge.last_build_summary, bridge.last_study_summary)
        with self._session_lock:
            held = self._session
            if held is not None and all(a is b for a, b in zip(held.inputs, inputs)):
                return held
            with self.app.doc_lock:
                log_entries = list(self.app.job_log)
            follower = getattr(self.app, 'run_follower', None)
            model_file = None if follower is None else follower.job_model_file

            def read(session):
                from ..api.run_pipeline import session_run_data
                return session_run_data(inputs[0], session, inputs[1], inputs[2], log_entries, model_file)
            try:
                data = self.app.worker_call(read)
            except WorkerCallError as exc:   # no session (replaced document) or a failure: the latter reported loudly
                if exc.worker_traceback:
                    self.app.report_error(f'Compare runs: This run could not be read: {exc}', exc.worker_traceback)
                return _Problem(SESSION_LABEL, f'This run cannot be read: {exc}')
            self._session = _SessionRun(data, inputs)
            return self._session

    def _runs(self, body):
        """[_SavedRun | _SessionRun | _Problem] of the request's runs, labels made unique."""
        entries = (body or {}).get('runs')
        if not isinstance(entries, list):
            raise ValueError('a compare request needs runs: [{kind: "folder", path} | {kind: "session"}]')
        runs = []
        for entry in entries:
            kind = (entry or {}).get('kind')
            if kind == 'session':
                runs.append(self._session_run())
            elif kind == 'folder':
                path = str(entry.get('path') or '')
                try:
                    runs.append(self._saved_run(path))
                except (OSError, ValueError) as exc:
                    runs.append(_Problem(os.path.basename(os.path.normpath(path)) or path,
                                         f'Not readable: {error_message(exc)}'))
            else:
                raise ValueError(f"run kind must be 'folder' or 'session', got {kind!r}")
        labels = run_compare.run_labels([run.label for run in runs])
        return runs, labels

    # ---- GET /api/compare, POST runs ----
    def texts(self, app, req):
        _bridge, refusal = self._session_state()
        return {'texts': {'empty': run_compare.EMPTY_TEXT, 'tips': run_compare.SECTION_TIPS,
                          'titles': run_compare.SECTION_TITLES, 'none': run_compare.NONE_TEXTS,
                          'differences_empty': run_compare.DIFFERENCES_EMPTY, 'session_label': SESSION_LABEL,
                          'reference': run_compare.REFERENCE_TEXT},
                'session': {'available': not refusal, 'message': refusal}}

    def runs(self, app, req):
        body = req.json or {}
        path, known = body.get('path'), body.get('known', [])
        if not path or not isinstance(path, str) or not os.path.isabs(path):
            raise ValueError(f'runs needs an absolute folder path, got {path!r}')
        if not isinstance(known, list) or not all(isinstance(entry, str) for entry in known):
            raise ValueError(f'runs needs known: the folder paths already in the list, got {known!r}')
        if not os.path.isdir(path):
            raise NotADirectoryError(f'{path} is not a folder')
        if os.path.isfile(os.path.join(path, _SUMMARY_FILE)):
            paths = [path]
        else:
            with os.scandir(path) as entries:
                paths = sorted(entry.path for entry in entries
                               if entry.is_dir() and os.path.isfile(os.path.join(entry.path, _SUMMARY_FILE)))
        threading.Thread(target=app.app_settings.remember_directory,
                         args=(paths[0] if paths else os.path.join(path, '.'), 'run'),
                         name='open_sol-web-remember-compare', daemon=True).start()
        problem = '' if paths else (f'{path} holds no saved run: a run folder has a summary.json (written by Save '
                                    'run or python -m open_sol run).')
        known = set(known)
        added = [entry for entry in paths if entry not in known]
        return {'paths': paths, 'added': added, 'problem': problem,
                'message': run_compare.added_runs_text(len(added), len(paths) - len(added)) if paths else ''}

    # ---- POST overview ----
    def overview(self, app, req):
        runs, labels = self._runs(req.json)
        summaries = [run.summary for run in runs]
        with app.doc_lock:
            registry = app.document.registry
        specs, problems = [], []
        for run in runs:
            try:
                specs.append(run.spec)
                problems.append(getattr(run, 'message', ''))
            except _READ_ERRORS as exc:
                specs.append(None)
                problems.append(run_compare.read_problem_text('model.json', error_message(exc)))
        parameters = [None if summary is None else summary.get('parameters') for summary in summaries]
        runs_json = []
        for index, (run, label, summary, problem) in enumerate(zip(runs, labels, summaries, problems)):
            title = (summary or {}).get('model', {}).get('title') or ''
            status = (summary or {}).get('status') or ''
            runs_json.append({'label': label, 'kind': run.kind if not isinstance(run, _Problem) else 'problem',
                              'title': title, 'status': status, 'problem': problem,
                              'info': run_compare.run_info_text(title, status, problem),
                              'path': getattr(run, 'path', ''), 'color': _run_color(index)})
        return {
            'runs': runs_json,
            'differences': run_compare.model_differences(specs, registry, parameters),
            'solvers': run_compare.solver_rows(summaries, registry),
            'cost': run_compare.cost_rows(summaries),
            'derived': run_compare.derived_rows(summaries),
            'curves': run_compare.curve_choices(summaries),
            'fields': run_compare.field_choices(summaries)}

    # ---- POST view, export_curves ----
    def _view(self, body):
        runs, labels = self._runs(body)
        choice = str(body.get('plot') or '')
        key = run_compare.curve_needs_results(choice)
        results, problems = None, []
        if key is not None:
            results = []
            for run, label in zip(runs, labels):
                try:
                    results.append(run.result(key))
                except _READ_ERRORS as exc:   # this run's curve stays empty, its problem joins the note
                    results.append(None)
                    problems.append(f"{label}: {run_compare.read_problem_text('results.npz', error_message(exc))}")
        plots, notes = run_compare.compare_curves(choice, labels, [run.summary for run in runs], results)
        note = ' '.join(problems + notes)
        points = choice.startswith('sweep:')
        run_count = len(runs)
        return View(plots, markers=lambda name, xy, series: points, note=lambda name, xy: note,
                    export_stem=lambda name: f"compare_{(name or choice).replace(':', '_')}",
                    empty_text='add runs that hold this result',
                    series_color=lambda name, xy, position, series: _run_color(
                        run_compare.curve_series_run(xy, run_count, position)),
                    series_dash=lambda name, xy, position, series: run_compare.curve_series_dash(
                        xy, run_count, position))

    def view(self, app, req):
        body = req.json or {}
        compared, files = self._files.resolve(body.get('compared'))
        return view_payload(app, self._view(body), compared, files)

    def export_curves(self, app, req):
        from ..io.model_io import export_curve_plots
        body = req.json or {}
        path = body.get('path')
        if not path or not isinstance(path, str):
            raise ValueError('an export needs path=')
        path = os.path.abspath(path)
        suffixes = _TABLE_SUFFIXES if not body.get('all') else _TABLE_SUFFIXES[:1]
        if os.path.splitext(path)[1].lower() not in suffixes:
            raise ValueError(f"Export file {path}: the name must end in {', '.join(suffixes)}.")
        view = self._view(body['request'])
        if body.get('all'):
            plots = {name: xy for name, xy in view.plots if xy is not None}
        else:
            shown = dict(view.plots).get(body.get('plot'))
            plots = {} if shown is None else {body.get('plot') or 'plot': shown}
        try:
            exported, title = curve_data_export(plots, ('Compared runs', {}), view.empty_text)
        except ValueError as exc:
            return {'available': False, 'message': str(exc)}
        try:
            export_curve_plots(exported, path, model=title)
        except EXPORT_ERRORS as exc:
            raise ValueError(f'Export failed: {error_message(exc)}') from exc
        return {'available': True, 'message': f'Curve data written to {path}', 'path': path}

    # ---- POST field ----
    def _image(self, app, label, field, spec):
        values, extent, _native = display_grid(field)
        values = np.ascontiguousarray(values)
        return {'label': label, 'available': True, 'array_id': app.store_array(values), 'shape': list(values.shape),
                'dtype': values.dtype.name, 'extent': [float(value) for value in extent], 'axes': list(field.axes),
                'title': field_title(field, spec), 'unit': field.info.unit, 'cmap': field.info.cmap,
                'resampled': _native is not None}

    def field(self, app, req):
        body = req.json or {}
        key = body.get('field')
        if not key or not isinstance(key, str):
            raise ValueError('field needs field="physics.component"')
        runs, labels = self._runs(body)
        fields, problems = [], []
        for run in runs:
            try:
                fields.append(run.field(key))
                problems.append(getattr(run, 'message', ''))
            except _READ_ERRORS as exc:   # a column with its problem text, as an unreadable run
                fields.append(None)
                problems.append(run_compare.read_problem_text('results.npz', error_message(exc)))
        shown = [field for field in fields if field is not None]
        if not shown:
            return {'available': False, 'message': f'No run holds the field {key}.'}
        signed = bool(shown[0].info.signed)
        value_range = run_compare.shared_range(shown)
        levels = field_color_levels(None, signed, value_range if value_range is not None else [0.0, 1.0])
        specs = [_title_spec(run) for run in runs]
        images = []
        for label, field, problem, spec in zip(labels, fields, problems, specs):
            if field is None:
                images.append({'label': label, 'available': False,
                               'message': problem or f'{label} has no field {key}.'})
            else:
                images.append(self._image(app, label, field, spec))
        differences, largest = [None], 0.0
        reference = fields[0]
        for label, field, spec in zip(labels[1:], fields[1:], specs[1:]):
            heading = run_compare.difference_heading(label, labels[0])
            if reference is None or field is None:
                differences.append({'label': label, 'heading': heading, 'available': False,
                                    'message': 'No difference: the reference run or this run lacks the field.'})
                continue
            difference = run_compare.field_difference(reference, field)
            if difference['field'] is None:
                differences.append({'label': label, 'heading': heading, 'available': False,
                                    'message': difference['note']})
                continue
            image = self._image(app, label, difference['field'], spec)
            image.update(heading=heading, text=run_compare.difference_text(difference, reference.info.unit),
                         note=difference['note'])
            differences.append(image)
            if np.isfinite(difference['max_abs']):
                largest = max(largest, difference['max_abs'])
        diff_levels = field_color_levels(None, True, [-largest, largest] if largest else [-1.0, 1.0])
        first = next(image for image in images if image['available'])
        resampled = any(image['available'] and image['resampled'] for image in images)
        return {'available': True, 'field': key, 'signed': signed, 'images': images, 'levels': levels,
                'differences': differences, 'diff_levels': diff_levels,
                'caption': run_compare.field_caption(first['title']),
                'difference_caption': run_compare.DIFFERENCE_CAPTION,
                'note': run_compare.RESAMPLED_NOTE if resampled else ''}


def _run_color(index):
    """Curve / run list colour of the run at `index` (results_plots.SERIES_COLORS by run order)."""
    return SERIES_COLORS[index % len(SERIES_COLORS)]


def _title_spec(run):
    """The run's ModelSpec for field titles; the stub when it has none or its model.json cannot be read (the overview
    shows that problem in the run list)."""
    try:
        spec = run.spec
    except _READ_ERRORS:
        spec = None
    return spec if spec is not None else _spec_stub()


def _spec_stub():
    """A ModelSpec for titles of a run without model.json (one mesh: no mesh names in the title)."""
    from ..model.spec import ModelSpec
    return ModelSpec()
