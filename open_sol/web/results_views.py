"""Server half of the browser Results panel's curve views: the session's feature results fetched once per build / study,
the live probe series, sweep / refinement progress and stored derived values tracked from the pump events, and each view
request ({view, choices..., compared}) turned into plots of unit groups, series, analytic overlays and compared curves
as stored float64 arrays. Every rule is app_state's (results_plots / results_tabs / results_field / results_text);
results_api routes the requests."""
import collections
import copy
import dataclasses
import json
import os
import threading
import types

import numpy as np

from ..app_state.canvas_scene import display_grid
from ..app_state.parameter_study import (PARAMETER_STUDY_EMPTY, parameter_study_plots,
                                         parameter_study_report)
from ..app_state.result_pages import PAGE_ONLY_KINDS, file_stem
from ..app_state.mesh_texts import field_mesh_name, several_meshes
from ..app_state.results_field import across_values_of, curves_by_name, derived_definition
from ..app_state.results_plots import (COMPARED_DASHES, POINT_MARKER, REFERENCE_COLOR, SERIES_COLORS, axis_label,
                                       compared_file_plots, compared_lines, feature_curve_lines, series_display_x,
                                       unique_tag, unit_group_text, unmatched_file_text, x_scale_of, xy_axis)
from ..app_state.results_profile import (PROFILE_EMPTY, PROFILE_HINT, ProfileRefused, curve_profile,
                                         drawn_line_profile, drawn_line_solution, line_curve_fetch,
                                         profile_analytic_name, profile_export_stem, profile_plots, profile_result,
                                         profile_text, read_line_curve, segment_profile)
from ..app_state.results_study import (CONVERGENCE_EMPTY, CONVERGENCE_REFERENCE_SERIES, ESTIMATION_EMPTY,
                                       ESTIMATION_LINE_SERIES, convergence_plots, convergence_report,
                                       estimation_plots, estimation_report)
from ..app_state.results_tabs import (FFT_DECIMATED_NOTE, PROBE_PREVIEW_NOTE, curve_result_keys,
                                      far_field_overlay_options, far_field_plots, far_field_polar, fft_eligible,
                                      fft_overlay_options, fft_plots, key_text, keys_by_kind, polar_curve_transform,
                                      probe_fft_curve, probe_plots, probes_decimated, ratio_plots,
                                      spectrum_overlay_series, spectrum_plots, sweep_info_text, sweep_overlay_lines,
                                      sweep_point_markers, sweep_view_plots, table_headers, table_overlay_column,
                                      table_x_columns, wavelength_labels, xy_table_view_xy)
from ..app_state.results_text import (BUILD_FAILED_REASON, RUN_DROPPED_REASON, RUN_NOTE, refinement_text,
                                      study_lost_reason, sweep_step_text)
from ..model.analytic import built_parameters, field_on_elements, is_wavelength_xy, parameters_with, split_key
from ..model.across_sweep import across_curve_plots
from ..model.derived_units import derived_temperatures, derived_units
from ..model.result_views import curve_error_notes, evaluate_derived_curves, fetch_feature_results
from ..viz.common import CELSIUS, ZERO_CELSIUS
from ..viz.result_plots import in_shown_units, table_row_texts, xy_series_groups

VIEWS = ('probes', 'fft', 'spectra', 'far_field', 'xy', 'derived_series', 'derived_curves', 'sweep', 'convergence',
         'estimation', 'parameter_study', 'profile')
_LIVE_FRAMES_KEPT = 8   # live_frame payloads kept for a Follow live read (newest)
_DASH = 'dash'
_REFERENCE_DASH = 'dot'


# ---- worker reads ----
def _results_and_parameters(session, keys):
    """(model.result_views.fetch_feature_results of keys, the session parameters as floats): one worker call."""
    return fetch_feature_results(session, keys), {name: float(value) for name, value in session.parameters.items()}


# ---- state kept from the pump events ----
class ResultsState:
    """Per-server results state: the fetched feature results of the current session, live probe series, the running
    sweep's partial table and progress line, the mesh refinement level, the derived values of the last run / Evaluate
    and the last live frames. Events come on the server's hook thread; a document replace (app.document_generation)
    resets everything."""

    def __init__(self, app):
        self._app = app
        self.lock = threading.RLock()
        self._fetch_lock = threading.Lock()
        self._generation = None
        # (build summary, study summary) of the last finished run whose session closed (a sweep whose last value
        # failed): the bridge drops that summary with its results_spec, the views keep it (sweep table, kept
        # values, convergence / estimation reports). Valid while the bridge holds that build. Under app.doc_lock.
        self.closed_study = None
        self._reset()
        for event_type, handler in (('built', self._on_built), ('build_failed', self._on_build_failed),
                                    ('study_started', self._on_study_started),
                                    ('study_finished', self._on_study_finished),
                                    ('study_failed', self._on_study_failed), ('sweep_step', self._on_sweep_step),
                                    ('sweep_value_done', self._on_sweep_value_done),
                                    ('live_results', self._on_live_results), ('live_frame', self._on_live_frame)):
            app.on_event(event_type, handler)

    def _reset(self):
        self.fetched_for = None          # (build summary, study summary) the results were fetched for
        self.results = {}                # (physics, feature) -> fetched result dict
        self.result_errors = []          # 'physics.feature: error' of the last fetch
        self.parameters = None           # session parameters of the last fetch
        self.wavelength_xy_keys = set()  # xy keys fetched versus wavelength (Spectra), kept until replaced
        self.live_series = {}            # (physics, feature) -> live timeseries dict
        self.live_sweep = None           # sweep table of the running sweep
        self.progress_text = ''          # 'Sweep 2/5: ...' / 'Mesh refinement level ...' while a run goes
        self.refinement_level = None
        self.running = False
        self.lost_reason = None          # why the worker holds no session for these results
        self.derived_values = {}         # name -> (derived_definition, value, error text or None)
        self.live_frames = collections.OrderedDict()   # live_frame id -> payload
        self.fft_cache = {}              # key -> (result, sample count, remove_mean, spectrum)
        self.profile_fetched = None      # (fetch key, build, study, read) of the last Line profile read

    def sync(self):
        """Reset after a document replace (new / open): its results belong to the old model."""
        with self._app.doc_lock:
            generation = self._app.document_generation
        with self.lock:
            if generation != self._generation:
                self._generation = generation
                self._reset()

    # ---- pump events (hook thread) ----
    # The hooks read app.bridge_state itself (under doc_lock), never results_api._bridge_snapshot: they act on the job
    # whose event this is (a current one) and maintain closed_study, which the snapshot applies. A replaced model's
    # results are hidden by WorkerJobs.results_stale (job generations, under doc_lock): no rule here.
    def _current(self, data):
        self.sync()
        return bool(data.get('current', True))

    def _on_built(self, data, job):
        if not self._current(data):   # a replaced model's job: WorkerJobs.results_stale hides its session
            return
        with self._app.doc_lock:   # lock order: doc_lock is never taken while self.lock is held
            spec = self._app.bridge_state.results_spec
        with self.lock:
            self.fetched_for, self.results, self.result_errors, self.parameters = None, {}, [], None
            self.live_series, self.fft_cache, self.lost_reason, self.derived_values = {}, {}, None, {}
            self.profile_fetched = None
            if self.running and self.refinement_level is not None:   # the next refinement level was built
                self.refinement_level += 1
                self.progress_text = self._refinement_text(spec, data['summary'])

    def _refinement_text(self, spec, summary):
        adaptation = spec.study.adaptation if spec is not None else None
        if adaptation is None or summary is None:
            return ''
        return refinement_text(self.refinement_level, adaptation.max_levels, summary)

    def _on_build_failed(self, data, job):
        if not self._current(data):
            return
        with self.lock:
            self.lost_reason, self.running, self.parameters = BUILD_FAILED_REASON, False, None

    def _on_study_started(self, data, job):
        if not self._current(data):
            return
        with self._app.doc_lock:
            spec, build = self._app.bridge_state.results_spec, self._app.bridge_state.last_build_summary
        with self.lock:
            self.running = True
            self.refinement_level = 0 if spec is not None and spec.study.adaptation is not None else None
            self.progress_text = self._refinement_text(spec, build) if self.refinement_level is not None else ''

    def _on_study_finished(self, data, job):
        if not self._current(data):
            return
        summary = data['summary'] or {}
        with self._app.doc_lock:
            spec = self._app.bridge_state.results_spec
            if not summary.get('session_live', True):
                self.closed_study = (self._app.bridge_state.last_build_summary, data['summary'])
        built = {} if spec is None else {derived.name: derived_definition(derived, curves_by_name(spec))
                                         for derived in spec.derived_values}
        with self.lock:
            self.running, self.progress_text, self.refinement_level, self.live_sweep = False, '', None, None
            self.derived_values = {name: (built.get(name), value, None)   # the run spec's definitions
                                   for name, value in ((summary.get('derived') or {}) | across_values_of(summary)).items()}
            if not summary.get('session_live', True):
                self.lost_reason, self.parameters = study_lost_reason(summary), None

    def _on_study_failed(self, data, job):
        if not self._current(data):
            return
        with self._app.doc_lock:
            spec = self._app.bridge_state.results_spec
        with self.lock:
            self.running, self.progress_text, self.refinement_level, self.live_sweep = False, '', None, None
            if spec is None:   # the bridge cleared it: e.g. a GPU OOM closed the session
                if self.lost_reason != BUILD_FAILED_REASON:   # a Compute whose build failed keeps that cause
                    self.lost_reason = RUN_DROPPED_REASON
                self.parameters = None

    def _on_sweep_step(self, data, job):
        if not self._current(data):
            return
        with self.lock:
            self.progress_text = sweep_step_text(data['index'], data['count'], data['parameter'], data['value'])
            if data['index'] == 0:   # a new sweep: drop the previous run's partial table
                self.live_sweep = None

    def _on_sweep_value_done(self, data, job):
        if self._current(data):
            with self.lock:
                self.live_sweep = data['sweep']

    def _on_live_results(self, data, job):
        if self._current(data):
            with self.lock:
                self.live_series.update(data['results'])

    def _on_live_frame(self, data, job):
        if self._current(data):
            with self.lock:
                self.live_frames[data['id']] = data
                while len(self.live_frames) > _LIVE_FRAMES_KEPT:
                    self.live_frames.popitem(last=False)

    # ---- reads ----
    def session_results(self, bridge, refusal):
        """{key: result dict} of the current session: fetched once per (build, study) when a session can be read
        (refusal None), else the last fetch (results of a run still going stay until its Built)."""
        build, study = bridge.last_build_summary, bridge.last_study_summary
        if refusal is None and build is not None:
            with self._fetch_lock:
                with self.lock:
                    fetched = self.fetched_for
                if fetched is None or fetched[0] is not build or fetched[1] is not study:
                    keys = tuple((physics, feature) for physics, feature, kind in build.feature_results
                                 if kind not in PAGE_ONLY_KINDS)
                    results, parameters = self._app.worker_call(_results_and_parameters, keys)
                    with self.lock:
                        self.fetched_for, self.parameters = (build, study), parameters
                        self.results = {key: value for key, value in results.items() if isinstance(value, dict)}
                        self.result_errors = [f'{key_text(key)}: {value}' for key, value in results.items()
                                              if not isinstance(value, dict)]
                        for key, value in self.results.items():
                            if is_wavelength_xy(value):
                                self.wavelength_xy_keys.add(key)
                            else:
                                self.wavelength_xy_keys.discard(key)
                        self.fft_cache = {}
        with self.lock:
            return dict(self.results)

    def curve_parameters(self, bridge, document_spec):
        """Parameters of the session when fetched, else those of the study summary / last build."""
        with self.lock:
            if self.parameters is not None:
                return dict(self.parameters)
        return built_parameters(bridge.results_spec or document_spec, bridge.last_study_summary)

    def derived_units(self, spec):
        """model.derived_units of spec's derived values, those of a result by the results fetched last."""
        return derived_units(spec, self._fetched_summary())

    def derived_temperatures(self, spec):
        """model.derived_units.derived_temperatures, as derived_units."""
        return derived_temperatures(spec, self._fetched_summary())

    def _fetched_summary(self):
        with self.lock:
            return {'results': {key_text(key): result for key, result in self.results.items()}}

    def timeseries(self, results, key):
        """Fetched timeseries of key, else its live preview, else None."""
        result = results.get(key)
        if isinstance(result, dict) and result.get('kind') == 'timeseries':
            return result
        with self.lock:
            return self.live_series.get(key)

    def probe_spectrum(self, key, result, remove_mean):
        """probe_spectrum of a probe, cached per (result, sample count, remove-mean)."""
        from ..viz.common import probe_spectrum
        sample_count = np.size(result['values'])
        with self.lock:
            cached = self.fft_cache.get(key)
        if cached is not None and cached[0] is result and cached[1:3] == (sample_count, remove_mean):
            return cached[3]
        spectrum = probe_spectrum(result['t'], result['values'], remove_mean)
        with self.lock:
            self.fft_cache[key] = (result, sample_count, remove_mean, spectrum)
        return spectrum

    def live_frame(self, frame_id):
        with self.lock:
            return self.live_frames.get(frame_id)


def tab_keys(build, wavelength_xy_keys):
    """{tab: ['physics.feature']} of the result tabs (results_tabs.keys_by_kind / curve_result_keys)."""
    if build is None:
        return {'probes': [], 'spectra': [], 'far_field': [], 'dft': [], 'xy': []}
    by_kind = keys_by_kind(build.feature_results)
    spectrum_keys, xy_table_keys = curve_result_keys(build.feature_results, wavelength_xy_keys)
    return {'probes': [key_text(key) for key in by_kind.get('timeseries', [])],
            'spectra': [key_text(key) for key in spectrum_keys],
            'far_field': [key_text(key) for key in by_kind.get('far_field', [])],
            'dft': [key_text(key) for key in by_kind.get('dft_fields', [])],
            'xy': [key_text(key) for key in xy_table_keys]}


# ---- views ----
@dataclasses.dataclass
class View:
    """One curve view's plots and hooks."""
    plots: list
    overlays: object = None          # (name, xy) -> ([line dicts], [error dicts])
    markers: object = None           # (name, xy, series) -> bool
    reference: object = None         # (name, xy, series) -> bool (grey dotted reference series)
    note: object = None              # (name, xy) -> str
    errors: list = dataclasses.field(default_factory=list)
    export_stem: object = None       # name (None: all plots) -> stem
    raw_keys: list = dataclasses.field(default_factory=list)
    table_keys: tuple = ()           # raw keys that are tables (exported as .csv by default)
    empty_text: str = 'compute first'
    raw_profile: str = ''            # 'Raw profile…' file name (export_profile of the same request); '' = none
    extra: dict = dataclasses.field(default_factory=dict)
    series_color: object = None      # (name, xy, position, series) -> colour (None: SERIES_COLORS by position)
    series_dash: object = None       # (name, xy, position, series) -> plot.js dash name (None: 'solid')


def _line(name, x, y, color, series=None, group=None, dash=_DASH, width=1.5):
    """Overlay line dict: drawn with `series` when it is drawn, with unit group `group` when it is shown, else
    always."""
    return {'name': name, 'x': np.asarray(x, dtype=np.float64), 'y': np.asarray(y, dtype=np.float64),
            'color': color, 'series': series, 'group': group, 'dash': dash, 'width': width}


def _feature_lines(context, target, result, color, series_tag=None, group_tag=None, **options):
    """Analytic curves of feature target on result as overlay lines (feature_curve_lines at the curve parameters) and
    their errors tagged like the lines."""
    lines, errors = feature_curve_lines(context.curves_of(target), result, context.parameters, **options)
    return ([_line(name, x, y, color, series_tag, group_tag) for name, x, y in lines],
            [{'text': text, 'series': series_tag, 'group': group_tag} for text in errors])


def _series_colors(xy):
    return {series: SERIES_COLORS[position % len(SERIES_COLORS)] for position, series in enumerate(xy['series'])}


def _keys(request, available):
    """(physics, feature) keys of the selected 'keys' (all when none is selected)."""
    chosen = [key for key in request.get('keys') or [] if key in available]
    return [split_key(key) for key in (chosen or available)]


def build_view(context, request):
    """View of a view request (request['view'] in VIEWS); context: build_context."""
    kind = request.get('view')
    if kind not in VIEWS:
        raise ValueError(f"view must be one of {', '.join(VIEWS)}, got {kind!r}")
    return globals()[f'_{kind}_view'](context, request)


def _run_note(context, text=''):
    return ' '.join(part for part in ((RUN_NOTE if context.running else ''), text) if part)


def _probes_view(context, request):
    keys = _keys(request, context.tabs['probes'])
    series = {key: context.state.timeseries(context.results, key) for key in keys}

    def overlays(name, xy):
        lines, errors = [], []
        for series_name, color in _series_colors(xy).items():
            key = split_key(series_name)
            more = _feature_lines(context, series_name, series.get(key), color, series_name)
            lines += more[0]
            errors += more[1]
        return lines, errors
    return View(probe_plots(series), overlays=overlays, markers=lambda name, xy, s: xy['x_label'] != 'Time',
                note=lambda name, xy: PROBE_PREVIEW_NOTE if xy is not None and xy.get('preview') else '',
                export_stem=lambda name: 'probes', raw_keys=keys)


def _fft_view(context, request):
    keys = _keys(request, context.tabs['probes'])
    remove_mean = bool(request.get('remove_mean', True))
    series = {key: context.state.timeseries(context.results, key) for key in keys}
    curves = []
    for key, result in series.items():
        if fft_eligible(result):
            curve = probe_fft_curve(key, result, remove_mean, context.state.probe_spectrum(key, result, remove_mean))
            if curve is not None:
                curves.append(curve)
    decimated = probes_decimated(series)

    def overlays(name, xy):
        lines, errors = [], []
        for series_name, color in _series_colors(xy).items():
            more = _feature_lines(context, series_name, series.get(split_key(series_name)), color, series_name,
                                  **fft_overlay_options(xy, series_name))
            lines += more[0]
            errors += more[1]
        return lines, errors
    return View(fft_plots(curves), overlays=overlays, note=lambda name, xy: FFT_DECIMATED_NOTE if decimated else '',
                export_stem=lambda name: 'probe_spectra')


def _spectra_view(context, request):
    keys = _keys(request, context.tabs['spectra'])
    ratios = bool(request.get('ratios'))
    results = {key: context.results.get(key) for key in keys}
    notes = {}
    if ratios:
        reference = request.get('reference') or None
        if reference is not None and reference not in context.tabs['spectra']:
            raise ValueError(f'reference {reference!r} is not a spectral result of this build')
        reference_key = None if reference is None else split_key(reference)
        plots, notes = ratio_plots(results, reference_key, context.results.get(reference_key))
    else:
        plots = spectrum_plots(results)

    def overlays(name, xy):
        lines, errors = [], []
        for series_name, color in _series_colors(xy).items():
            result = context.results.get(split_key(series_name))
            target_series, any_series = spectrum_overlay_series(result, name, ratios)
            more = _feature_lines(context, series_name, result, color, series_name, series=target_series,
                                  x_scale=x_scale_of(xy), any_series=any_series)
            lines += more[0]
            errors += more[1]
        return lines, errors
    return View(plots, overlays=overlays, markers=lambda name, xy, s: not ratios,
                note=lambda name, xy: _run_note(context, notes.get(name, '') if ratios else ''),
                export_stem=lambda name: ((f'{name}_ratio' if name else 'spectra_ratio') if ratios
                                          else name or 'spectra'),
                raw_keys=keys)


def _far_field_view(context, request):
    key_name = request.get('key')
    if key_name not in context.tabs['far_field']:
        return View([], empty_text='compute first')
    key = split_key(key_name)
    result = context.results.get(key)
    labels = wavelength_labels(result)
    index = int(request.get('frequency_index') or 0)
    index = index if 0 <= index < len(labels) else 0
    plots = far_field_plots(key, result, index)
    extra = {'wavelengths': labels, 'frequency_index': index, 'polar': None}
    if isinstance(result, dict) and labels:
        angles, normalised = far_field_polar(result, index)
        closed_angles, closed = np.append(angles, angles[:1]), np.append(normalised, normalised[:1])
        polar_lines = [_line(None, closed * np.cos(closed_angles), closed * np.sin(closed_angles),
                             SERIES_COLORS[0], dash='solid', width=2.0)]
        wavelength = float(np.atleast_1d(result['wavelength'])[index])
        lines, _errors = feature_curve_lines(context.curves_of(key_name), result, context.parameters,
                                             wavelength=wavelength, transform=polar_curve_transform)
        polar_lines += [_line(name, x, y, SERIES_COLORS[0]) for name, x, y in lines]   # the dB view reports
        extra['polar'] = polar_lines

    def overlays(name, xy):
        return _feature_lines(context, key_name, result, SERIES_COLORS[0], **far_field_overlay_options(xy))
    return View(plots, overlays=overlays, note=lambda name, xy: _run_note(context),
                export_stem=lambda name: f'{name}_far_field', raw_keys=[key], extra=extra)


def _xy_view(context, request):
    key_name = request.get('key')
    if key_name not in context.tabs['xy']:
        return View([], extra={'table': None, 'x_columns': [''], 'x_column': '', 'plot_visible': True})
    key = split_key(key_name)
    result = context.results.get(key)
    is_table = isinstance(result, dict) and result.get('kind') == 'table'
    curve_columns = [curve.x_column for curve in context.curves_of(key_name)]
    choices, chosen = (table_x_columns(result, curve_columns, request.get('x_columns') or [],
                                       request.get('x_column') or '') if is_table else ([''], ''))
    xy = xy_table_view_xy(result, chosen)
    x_column = table_overlay_column(result, chosen)
    extra = {'x_columns': choices, 'x_column': chosen,
             'plot_visible': (xy is not None and bool(xy['series'])) or result is None or not is_table,
             'table': None if not is_table else {
                 'headers': table_headers(in_shown_units(result)),
                 'rows': table_row_texts(in_shown_units(result))}}

    def overlays(name, xy):
        lines, errors = [], []
        for series_name, color in _series_colors(xy).items():
            more = _feature_lines(context, key_name, result, color, series_name, series=series_name,
                                  x_scale=x_scale_of(xy), any_series=False, x_column=x_column)
            lines += more[0]
            errors += more[1]
        more = _feature_lines(context, key_name, result, SERIES_COLORS[0], group_tag=0, series='',
                              x_scale=x_scale_of(xy), x_column=x_column)
        return lines + more[0], errors + more[1]
    return View([(key_name, xy)], overlays=overlays, markers=lambda name, xy, s: is_table,
                note=lambda name, xy: _run_note(context), export_stem=lambda name: name or 'curves',
                raw_keys=[key], table_keys=(key,) if is_table else (), extra=extra)


def _derived_series_view(context, request):
    xy = (context.study or {}).get('derived_series')
    plots = [] if not xy else [('Derived values along the study', {
        **xy, 'x': np.asarray(xy['x'], dtype=np.float64),
        'series_units': {name: context.units.get(name, '') for name in xy['series']},
        'temperatures': tuple(context.temperatures & set(xy['series'])),
        'series': {name: np.asarray(values, dtype=np.float64) for name, values in xy['series'].items()}})]
    return View(plots, markers=lambda name, xy, s: True,
                note=lambda name, xy: _run_note(context, 'Derived values of the fields at every stored time or '
                                                         'wavelength of the last run'),
                export_stem=lambda name: 'derived_series', empty_text='run a time-dependent or frequency-domain study')


def _derived_curves_view(context, request):
    curves = context.derived_curves
    errors, plots = [], []
    run_spec, empty_text = copy.copy(context.curve_spec), 'run the study first'
    run_spec.derived_curves = curves
    if run_spec.run_curves() and context.refusal is None:
        plots = context.app.worker_call(evaluate_derived_curves, run_spec.run_curves())
    plots += across_curve_plots(run_spec, (context.study or {}).get('sweep'))
    if run_spec.across_curves() and parameter_study_report(context.study) is not None:
        empty_text = 'the curves over the sweep of every run are in the Parameter study tab'
    failures = [f'{name}: {error}' for _plot, _xy, plot_errors in plots for name, error in plot_errors.items()]
    if failures:
        errors.append('Derived curves not drawn: ' + '; '.join(failures))
    tolerances = {curve.name: curve.tolerance for curve in curves}
    return View([(plot, xy) for plot, xy, _errors in plots], errors=errors,
                reference=lambda name, xy, s: s in (xy.get('reference_series') or {}).values(),
                note=lambda name, xy: _run_note(context, '; '.join(curve_error_notes(xy, tolerances))),
                export_stem=lambda name: name or 'derived_curves', empty_text=empty_text)


def _sweep_view(context, request):
    study_sweep = (context.study or {}).get('sweep')
    with context.state.lock:
        live_sweep = context.state.live_sweep
    sweep = study_sweep or live_sweep
    plots, quantities, value_results, errors = (
        sweep_view_plots(sweep, context.units, context.temperatures)) if sweep else ([], {}, {}, [])
    curve_spec = context.curve_spec

    def overlays(name, xy):
        quantity = quantities.get(name)
        if not sweep or quantity is None:
            return [], []
        drawn = tuple(_series_colors(xy).items())
        lines, line_errors = sweep_overlay_lines(
            sweep, quantity, drawn, x_scale_of(xy), value_results.get(name, {}), curve_spec, context.curves_of,
            context.derived_values, lambda value: parameters_with(curve_spec, sweep['parameter'], value))
        return ([_line(line_name, x, y, color, series, dash=_REFERENCE_DASH if style == 'reference' else _DASH,
                       width=2.5 if style == 'reference' else 1.5)
                 for line_name, x, y, color, style, series in lines],
                [{'text': text, 'series': None, 'group': None} for text in line_errors])
    return View(plots, overlays=overlays, errors=errors,
                markers=lambda name, xy, s: sweep_point_markers(quantities.get(name, ('', '', '')), xy, s),
                note=lambda name, xy: _run_note(context), export_stem=lambda name: name or 'sweep',
                empty_text='run a sweep first',
                extra={'info': sweep_info_text(sweep, sweep is not None and not study_sweep)})


def _convergence_view(context, request):
    report = convergence_report(context.study)
    reference = CONVERGENCE_REFERENCE_SERIES
    return View(convergence_plots(report, context.curve_spec),
                markers=lambda name, xy, s: s not in reference, reference=lambda name, xy, s: s in reference,
                note=lambda name, xy: _run_note(context), export_stem=lambda name: name or 'convergence',
                empty_text=CONVERGENCE_EMPTY)


def _estimation_view(context, request):
    return View(estimation_plots(estimation_report(context.study)),
                markers=lambda name, xy, s: s not in ESTIMATION_LINE_SERIES,
                note=lambda name, xy: _run_note(context), export_stem=lambda name: name or 'estimation',
                empty_text=ESTIMATION_EMPTY)


def _parameter_study_view(context, request):
    """Histograms (a line), scatter plots (markers without a line), the lines of a grid and the curves over the sweep in
    every run of a parameter study; the limits as grey dotted lines."""
    report = parameter_study_report(context.study)
    names = set() if not report else {f'Spread of {name}' for name in report['statistics']}
    limits = ('lower limit', 'upper limit')
    return View(parameter_study_plots(report, context.units, context.temperatures, context.curve_spec),
                markers=lambda name, xy, s: s not in limits and name not in names,
                reference=lambda name, xy, s: s in limits,
                series_dash=lambda name, xy, position, s: 'solid' if name in names or xy.get('connected') else 'none',
                note=lambda name, xy: _run_note(context), export_stem=lambda name: name or 'parameter_study',
                empty_text=PARAMETER_STUDY_EMPTY)


def _fetched(context, fetch_key, read):
    """read() once per (fetch key, build, study): the Line profile's session read (an expression edit redraws from
    it); fetch_key None: always read."""
    state, build, study = context.state, context.build, context.study
    with state.lock:
        cached = state.profile_fetched
    if (fetch_key is not None and cached is not None and cached[0] == fetch_key and cached[1] is build
            and cached[2] is study):
        return cached[3]
    value = read()
    if fetch_key is not None:
        with state.lock:
            state.profile_fetched = (fetch_key, build, study, value)
    return value


def _field_mesh(context, field_data):
    """Mesh name of a FieldData of the results ('' with one mesh)."""
    if field_data is None or not several_meshes(context.curve_spec):
        return ''
    return field_mesh_name(field_data, context.curve_spec)


def _drawn_solution(context, query, field_data, start, end):
    """drawn_line_solution of a line over the shown field on triangles or cut of tetrahedra, None where the picture is
    read: a frame, a kept sweep value, a field shown unfolded, a session that is busy or gone."""
    if (any(query.get(key) not in (None, '') for key in ('live', 'dft', 'kept')) or context.running
            or context.refusal is not None or field_data.unfolded or start == end
            or not field_on_elements(context.curve_spec, field_data.physics)):
        return None
    index = query.get('snapshot')
    return context.app.worker_call(drawn_line_solution, f'{field_data.physics}.{field_data.component}',
                                   field_data.plane, None if index in (None, '') else int(index), start, end)


def line_profile(context, request):
    """Profile dict of a Line profile request: {curve: line analytic curve name, plane?: the Field tab's cut 'z:<m>'}
    or {line: {p0, p1}, field: the shown field's query} (a drawn line); None without a choice. ProfileRefused when it
    cannot be shown."""
    curve_name, line = request.get('curve'), request.get('line')
    if curve_name:
        with context.app.doc_lock:
            curve = copy.deepcopy(context.app.document.spec.analytic_curve(curve_name))   # KeyError: gone
            spec = context.app.document.spec.copy()
        if context.build is None or context.refusal is not None:
            raise ProfileRefused(f'{curve_name}: build or compute first (the profile reads the final state).'
                                 if context.build is None else f'{curve_name}: {context.refusal}')
        plane = request.get('plane')
        default_plane = None if not plane or not str(plane).startswith('z:') else ('z', float(str(plane)[2:]))
        plan = line_curve_fetch(curve, spec, context.parameters, context.study, default_plane)
        data = _fetched(context, plan['fetch_key'], lambda: context.app.worker_call(read_line_curve, plan))
        if plan['kind'] in ('segment', 'segment_snapshot'):
            return segment_profile(curve, data, context.parameters, False, plan.get('moment'))
        return curve_profile(spec, curve, context.parameters, data, plan.get('moment'), False,
                             _field_mesh(context, data[0] if isinstance(data, list) else data))
    if line:
        query = request.get('field')
        if not isinstance(query, dict):
            raise ValueError('a drawn line profile needs field= (the query of the field it was drawn on)')
        start, end = (tuple(float(value) for value in line[point]) for point in ('p0', 'p1'))
        key = 'drawn line: ' + json.dumps(query, sort_keys=True)

        def read():   # the field and its display grid (costly on graded cells): once per field, not per drag move
            field_data = context.read_field(query)
            return field_data, display_grid(field_data)
        field_data, display = _fetched(context, key, read)
        return drawn_line_profile(field_data, start, end, mid_run=bool(query.get('live')),
                                  mesh=_field_mesh(context, field_data), display=display,
                                  solution=_drawn_solution(context, query, field_data, start, end))
    return None


def _profile_view(context, request):
    errors, info = [], PROFILE_HINT
    try:
        profile = line_profile(context, request)
    except ProfileRefused as refused:
        profile = None
        if refused.error:
            errors.append(str(refused))
        else:
            info = str(refused)
    if profile is not None:
        info = profile_text(profile)
        if profile.get('error'):
            errors.append(profile['error'])

    def overlays(name, xy):
        analytic = (profile or {}).get('analytic')
        if analytic is None:
            return [], []
        return [_line(profile_analytic_name(profile), analytic[0], analytic[1], SERIES_COLORS[0], width=2.0)], []
    return View(profile_plots(profile), overlays=overlays, errors=errors,
                export_stem=lambda name: profile_export_stem(profile), empty_text=PROFILE_EMPTY,
                raw_profile=profile_result(profile)[1] if profile is not None else '',
                extra={'info': info})


# ---- context ----
def build_context(app, state, bridge, refusal, read_field=None):
    """Everything a view reads, gathered once: the session results (fetched when readable), the document's analytic /
    derived definitions (copies), the curve parameters, the tab keys and the run state; read_field(query dict) ->
    FieldData of a Field tab query (results_api: drawn line profiles)."""
    state.sync()
    results = state.session_results(bridge, refusal)
    with app.doc_lock:
        spec = app.document.spec
        analytic = copy.deepcopy(spec.analytic_curves)
        derived_values = copy.deepcopy(spec.derived_values)
        derived_curves = copy.deepcopy(spec.derived_curves)
        curve_spec = (bridge.results_spec or spec).copy()
        document_spec = spec.copy()
    with state.lock:
        wavelength_keys, running = set(state.wavelength_xy_keys), state.running

    def curves_of(target):
        return [curve for curve in analytic if curve.target == target]
    return types.SimpleNamespace(
        app=app, state=state, results=results, study=bridge.last_study_summary, build=bridge.last_build_summary,
        refusal=refusal, curves_of=curves_of, derived_values=derived_values, derived_curves=derived_curves,
        curve_spec=curve_spec, parameters=state.curve_parameters(bridge, document_spec), running=running,
        tabs=tab_keys(bridge.last_build_summary, wavelength_keys), read_field=read_field,
        units=state.derived_units(curve_spec), temperatures=state.derived_temperatures(curve_spec))


# ---- compared data (Compare data) ----
class ComparedFiles:
    """Curve data files read for Compare data, cached per (path, modification time)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._files = {}

    def read(self, path):
        """(stem, {plot name: xy}) of a curve data file (results_plots.compared_file_plots)."""
        path = os.path.abspath(str(path))
        stamp = os.stat(path).st_mtime_ns
        with self._lock:
            cached = self._files.get(path)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        read = compared_file_plots(path)
        with self._lock:
            self._files[path] = (stamp, read)
        return read

    def resolve(self, compared):
        """[(kind, tag, payload)] of the browser's compared sets [{kind: 'file' | 'run', tag, path?, plot?}] and the
        'All plots' files (stem, plot names) for the unmatched check."""
        entries, files, tags = [], [], set()
        for entry in compared or []:
            kind, tag = entry.get('kind'), unique_tag(str(entry.get('tag') or ''), tags)
            tags.add(tag)
            if kind == 'run':
                entries.append(('run', tag, str(entry['plot'])))
            elif kind == 'file':
                stem, plots = self.read(entry['path'])
                plot = entry.get('plot')
                if plot is None:
                    entries.append(('match', tag, plots))
                    files.append((stem, list(plots)))
                elif plot not in plots:
                    raise ValueError(f'{entry["path"]} holds no plot {plot!r} (it has {", ".join(plots)})')
                else:
                    entries.append(('plot', tag, plots[plot]))
            else:
                raise ValueError(f"compared set kind must be 'file' | 'run', got {kind!r}")
        return entries, files


# ---- payload ----
def _in_celsius(xy, lines):
    """(xy, overlay lines) with the absolute temperatures among the series (xy['temperatures'], in K) in degrees C; a
    line of such a series, or of a plot of temperatures alone, goes along. A rise stays in K."""
    hot = set(xy['temperatures'])
    shown = dict(xy, series={name: np.asarray(values, dtype=np.float64) - ZERO_CELSIUS if name in hot else values
                             for name, values in xy['series'].items()},
                 series_units={**(xy.get('series_units') or {}), **dict.fromkeys(hot, CELSIUS)})
    return shown, [dict(line, y=line['y'] - ZERO_CELSIUS) if line['series'] in hot
                   or line['series'] is None and hot == set(xy['series']) else line for line in lines]


def view_payload(app, view, compared=(), unmatched_files=(), celsius=False):
    """JSON of a View: per plot its axis texts, unit groups, series (stored float64 x / y, colour, markers),
    overlay lines and errors tagged by series / group, compared curves per group, note, export stem. celsius: the
    absolute temperatures in degrees C (the PlotStyle's temperature_unit; exported data stay in K)."""
    run_plots = {name: xy for name, xy in view.plots if xy is not None}
    stored = {}

    def store(array):
        array = np.ascontiguousarray(array, dtype=np.float64)
        key = id(array)
        if key not in stored:
            stored[key] = (array, app.store_array(array))
        return stored[key][1]

    plots = []
    for name, xy in view.plots:
        note = view.note(name, xy) if view.note is not None else ''
        if xy is None:
            plots.append({'name': str(name), 'empty': True, 'note': note, 'groups': [], 'series': [],
                          'overlays': [], 'overlay_errors': [], 'compared': [], 'compared_errors': {},
                          'export_stem': file_stem(view.export_stem(name) if view.export_stem else name)})
            continue
        overlays, overlay_errors = view.overlays(name, xy) if view.overlays is not None else ([], [])
        if celsius and xy.get('temperatures'):
            xy, overlays = _in_celsius(xy, overlays)
        groups = xy_series_groups(xy)
        x_display, x_label, x_units = xy_axis(xy)
        shared_x = store(x_display)
        group_of = {series: index for index, (_unit, names, _label) in enumerate(groups) for series in names}
        series = []
        for position, (series_name, values) in enumerate(xy['series'].items()):
            values = np.asarray(values, dtype=np.float64)
            own_x = (xy.get('series_x') or {}).get(series_name)
            reference = bool(view.reference(name, xy, series_name)) if view.reference is not None else False
            markers = bool(view.markers(name, xy, series_name)) if view.markers is not None else False
            series.append({'name': str(series_name), 'group': group_of[series_name],
                           'x': shared_x if own_x is None else store(series_display_x(xy, series_name)),
                           'y': store(values), 'n': int(values.size),
                           'color': REFERENCE_COLOR if reference else (
                               SERIES_COLORS[position % len(SERIES_COLORS)] if view.series_color is None
                               else view.series_color(name, xy, position, series_name)),
                           'dash': _REFERENCE_DASH if reference else (
                               'solid' if view.series_dash is None
                               else view.series_dash(name, xy, position, series_name)),
                           'width': 2.5 if reference else 1.5,
                           'marker': POINT_MARKER[0] if markers else '', 'markerSize': POINT_MARKER[1],
                           'empty': not bool(np.any(np.isfinite(values)))})
        group_json, compared_json, compared_errors = [], [], {}
        for index, (unit, names, label) in enumerate(groups):
            y_label, y_units = axis_label(label, unit)
            group_json.append({'unit': unit, 'text': unit_group_text(unit, names), 'y_label': y_label,
                               'y_units': y_units, 'series': list(names)})
            # the compared data are in K: those of the series of this group alone, where temperatures have their own
            lines, error = compared_lines(compared, name, run_plots, 'K' if unit == CELSIUS else unit, x_label, x_units)
            if unit == CELSIUS:
                lines = [(*line[:4], line[4] - ZERO_CELSIUS) for line in lines]
            others = tuple(f'{other} (' for other in xy['series'] if celsius and group_of[other] != index)
            lines = [line for line in lines if not (others and line[2].startswith(others))]
            for set_index, position, line_name, x, y in lines:
                compared_json.append({'group': index, 'set': set_index, 'name': line_name, 'x': store(x),
                                      'y': store(y), 'color': SERIES_COLORS[position % len(SERIES_COLORS)],
                                      'dash': COMPARED_DASHES[set_index % len(COMPARED_DASHES)]})
            if error:
                compared_errors[index] = error
        plots.append({
            'name': str(name), 'empty': False, 'x_label': x_label, 'x_units': x_units,
            'log_x': bool(xy.get('log_x', False)), 'log_y': bool(xy.get('log_y', False)),
            'has_log': 'log_x' in xy or 'log_y' in xy, 'note': note, 'groups': group_json, 'series': series,
            'overlays': [dict(line, x=store(line['x']), y=store(line['y'])) for line in overlays],
            'overlay_errors': overlay_errors, 'compared': compared_json, 'compared_errors': compared_errors,
            'export_stem': file_stem(view.export_stem(name) if view.export_stem else name)})
    errors = list(view.errors)
    view_names = [name for name, _xy in view.plots]
    for stem, file_plots in unmatched_files:
        text = unmatched_file_text(stem, file_plots, view_names)
        if text:
            errors.append(text)
    extra = dict(view.extra)
    if extra.get('polar'):
        extra['polar'] = [dict(line, x=store(line['x']), y=store(line['y'])) for line in extra['polar']]
    return {'available': True, 'plots': plots, 'errors': errors, 'empty_text': view.empty_text,
            'all_stem': file_stem(view.export_stem(None) if view.export_stem else 'curves', 'curves'),
            'raw': [{'route': 'export_result', 'body': {'key': key_text(key)}, 'label': f'Raw result: {key_text(key)}…',
                     'name': file_stem(key_text(key)) + ('.csv' if key in view.table_keys else '.npz')}
                    for key in view.raw_keys] + ([{'route': 'export_profile', 'body': {}, 'label': 'Raw profile…',
                                                   'name': view.raw_profile}]
                                                 if view.raw_profile else []),
            **extra}
