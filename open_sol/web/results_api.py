"""Results routes of the web server (the data side of results.js): the result views of the current run, session /
snapshot / kept sweep value / live / DFT field replies with their colour limits, replay frames, colormap tables, the
curve views (results_views), derived values, every export (field, volume, figure, curve data, raw result, derived table)
and the Viewer tab's field page. Session reads go to the worker through app.worker_call; every rule is app_state's
(results_field / results_tabs / results_text / result_pages).

  GET  /api/results                         views of the current run (choices, tabs, banners, snapshots)
  GET  /api/results/field?physics&component&plane&snapshot&kept&unfold&live&dft...   one field's reply (title,
                                            colour levels, note; no arrays: the model canvas draws the field)
  GET  /api/results/frames?physics&component&plane&kept   prepare a replay (held): {count, frame_bytes, message}
  GET  /api/results/frame?physics&component&plane&kept&unfold&index   one frame's reply (fixed colour limits)
  GET  /api/results/snapshot_label?physics&component&plane&index&kept&fps   slider label + replay rate text
  GET  /api/results/cut_centres?physics     3D, several meshes: the physics' own cut positions
  GET  /api/results/colormap?name           (256, 3) uint8 table (binary)
  GET  /api/results/derived                 Derived values rows of the stored values
  POST /api/results/evaluate                evaluate the derived values (current definitions) -> rows
  POST /api/results/view {view, ...}        a curve view (results_views.VIEWS)
  POST /api/results/compare_file {path, tags}
  POST /api/results/export_{field,volume,figure,curves,result,derived} {..., path}
  POST /api/results/export_html {field | what, dft?, kept?, fields?}; GET /page/<id>   the Viewer tab's page (its
                                            iframe; kept: the index of the sweep value or run whose fields it shows)
  POST /api/results/export_profile {request, path}   Raw profile of a Line profile view request
  POST /api/results/keep_adapted_mesh {}              Convergence: the last level's meshes become model meshes
  POST /api/results/use_fitted {}                     Estimation: the parameters set to the fitted values
For the other modules (register): app.read_results_field (scene_api's canvas field), app.read_results_frames /
results_replay_count / results_session_refusal (animation_api's canvas animation), app.results_bridge (every view).
"""
import dataclasses
import math
import os
import threading
import types

import numpy as np

from ..app_state.canvas_scene import display_grid
from ..app_state.mesh_texts import field_mesh_name
from ..app_state import results_field, results_plots, results_tabs
from ..app_state.result_pages import (MODE_DEFAULT_GROUPS, MODE_PAGE_ASK_BYTES, MODE_PAGE_TITLE, RESULTS_VIEWER_EMPTY,
                                      RESULTS_VIEWER_LARGE, RESULTS_VIEWER_STALE, RESULTS_VIEWER_TIP,
                                      RESULTS_VIEWER_WRITING, file_stem, film_view_keys, mode_page_groups,
                                      mode_shape_keys, page_path, page_target)
from ..app_state.canvas_field import shown_zero
from ..app_state.results_field import (COLORMAPS, FIELD_DEFAULT_COLORMAP, colormap_table,
                                       derived_export_table, derived_rows, evaluate_across_sweep,
                                       evaluate_derived_with_definitions,
                                       field_color_levels, field_export_text,
                                       frames_range, kept_case_texts, kept_cases, kept_snapshot_list,
                                       kept_snapshots, labelled_field, last_case,
                                       plane_centres,
                                       plane_choices, raw_result_problem, replay_frames_text, replay_rate_text,
                                       results_case_values, run_labelled,
                                       snapshot_label, snapshot_moment, snapshot_plane, snapshot_start,
                                       stored_snapshot_problem,
                                       unstored_cut_message, volume_export_text, PLANE_AXIS_LABELS)
from ..app_state.results_plots import EXPORT_ERRORS, compared_file_choices, curve_data_export
from ..app_state.results_profile import NO_PROFILE, PROFILE_CHOICE_TIP, ProfileRefused, profile_choices, profile_result
from ..app_state import results_study
from ..app_state.results_study import (adapted_level_spec, can_keep_adapted_meshes, convergence_info,
                                       convergence_report, convergence_table, estimation_data_rows,
                                       estimation_parameter_rows, estimation_report, estimation_state_text,
                                       estimation_statistics_text, keep_adapted_mesh_text, last_level,
                                       level_label_text, results_level_text, richardson_text,
                                       use_fitted_values)
from ..app_state import parameter_study
from ..app_state.results_tabs import dft_field_data, dft_intensity_choices, key_text, wavelength_labels
from ..app_state.results_text import (SECTORS_TIP, built_text, field_choice_text, field_list_tip, field_title,
                                      out_of_date_text, physics_text, sectors_table, study_finished_text,
                                      study_lost_reason)
from ..app_state.defaults import USER_ERRORS as USER_EDIT_ERRORS   # a refused document edit
from ..app_state.tree import derived_operation_text
from ..model.analytic import split_key
from ..model.expressions import error_message
from .jsonify import ARRAY_KEY
from .results_views import (ComparedFiles, ResultsState, build_context, build_view, line_profile, tab_keys,
                            view_payload)

ROUTE_PREFIX = '/api/results'
PAGE_PREFIX = '/page/'
FPS_RANGE = (1, 60)   # replay frame rates offered
_NO_BUILD = 'No results yet: build or compute the model first.'
_BUSY = 'A job is running: results are fetched when it has finished.'
_TABLE_SUFFIXES = ('.npz', '.csv')
_PLOT_SUFFIXES = ('.pdf', '.svg', '.eps', '.png')
# tooltips and fixed texts of the Results tabs (JS shows them as given)
_TEXTS = {name.lower(): getattr(module, name) for module, names in (
    (results_field, ('PLANE_AXIS_TIP', 'PLANE_POSITION_TIP', 'UNFOLD_TIP', 'SHOW_MESH_TIP',
                     'PLAY_TIP', 'FIXED_LIMITS_TIP', 'EXPORT_VOLUME_TIP', 'EXPORT_TABLE_TIP', 'NO_SNAPSHOTS')),
    (results_tabs, ('RESULT_LIST_TIP', 'SPECTRUM_SHOW_TIP', 'SPECTRUM_PLOT_TIP', 'DFT_NOTE', 'DFT_TIP', 'TABLE_X_TIP',
                    'XY_SERIES_TIP', 'POLAR_TITLE', 'SPECTRUM_SHOW_CHOICES')),
    (results_plots, ('COMPARE_TIP', 'EXPORT_DATA_TIP')),
    (results_study, ('CONVERGENCE_TABLE_TIP', 'CONVERGENCE_PLOT_TIP', 'KEEP_MESH_TIP', 'PARAMETERS_TABLE_TIP',
                     'DATA_TABLE_TIP', 'USE_FITTED_TIP'))) for name in names}
_TEXTS.update(derived_headers=list(results_field.DERIVED_HEADERS), sectors_tip=SECTORS_TIP,
              profile_choice_tip=PROFILE_CHOICE_TIP, viewer_tip=RESULTS_VIEWER_TIP, viewer_empty=RESULTS_VIEWER_EMPTY,
              viewer_stale=RESULTS_VIEWER_STALE, viewer_writing=RESULTS_VIEWER_WRITING,
              viewer_large=RESULTS_VIEWER_LARGE,
              parameter_columns=list(results_study.PARAMETER_COLUMNS),
              data_columns=list(results_study.DATA_COLUMNS),
              statistics_columns=list(parameter_study.STATISTICS_COLUMNS),
              statistics_tip=parameter_study.STATISTICS_TIP,
              sensitivity_columns=list(parameter_study.SENSITIVITY_COLUMNS),
              sensitivity_tip=parameter_study.SENSITIVITY_TIP,
              unused_columns=list(parameter_study.UNUSED_COLUMNS), unused_tip=parameter_study.UNUSED_TIP)


def register(app):
    routes = _ResultsRoutes(app)
    app.read_results_field = routes.read_shown_field   # scene_api's canvas field view: the Field tab's read
    app.read_results_frames = routes.read_shown_frames  # animation_api's replay: the Field tab's Play frames
    app.results_replay_count = routes.replay_count      # animation_api's choices: (count, timed) without a read
    app.results_session_refusal = lambda: _session_refusal(_bridge_snapshot(app), routes._state)   # None: readable
    app.results_state = routes._state                  # _bridge_snapshot: whose session the bridge holds
    # THE read of the bridge state for every other module (server /api/state, run_api, flow_api, mesh_api, scene_api):
    # app.results_bridge() -> {results_spec, last_build_summary, last_study_summary, busy}, None-s for a replaced model
    app.results_bridge = lambda: _bridge_snapshot(app)
    app.route('GET', ROUTE_PREFIX, routes.get)
    app.route('POST', ROUTE_PREFIX, routes.post)
    app.route('GET', PAGE_PREFIX, routes.page)


# ---- worker-side reads (run inside app.worker_call; CPU data only) ----
def _shown_cut_samples(app):
    """StudySpec.cut_samples of the open document (None: not set or no number above 0), which the canvas reads of a live
    or kept solution follow without a new run. Takes doc_lock."""
    with app.doc_lock:
        samples = app.document.spec.study.cut_samples
    return samples if isinstance(samples, int) and not isinstance(samples, bool) and samples > 0 else None


def _state_field(session, physics, component, plane, native_export=False, cut_samples=None):
    """The session state (Session.canvas_field); native_export: a resampled one again on its native cells (Session.field
    native, the Export data rule)."""
    session.cut_samples = cut_samples
    field = session.canvas_field(component, physics, plane=plane)
    if native_export and field.native_shape is not None:
        return session.field(component, physics, plane=plane, native=True)
    return field


def _snapshot_frames(session, key, plane, cut_samples=None):
    from ..model.session import read_snapshot_field
    session.cut_samples = cut_samples
    return [read_snapshot_field(session, index, key, plane) for index in range(len(session.snapshots))]


def _read_snapshot(session, index, key, plane, cut_samples=None):
    from ..model.session import read_snapshot_field
    session.cut_samples = cut_samples
    return read_snapshot_field(session, index, key, plane)


class _Refused(Exception):
    """A request the results cannot serve now: {available: False, message} (not an error)."""


FieldRefused = _Refused   # public name of the refusal app.read_results_field raises (str(exc) = the message)
_NO_REPLAY_TEXT = 'A live frame or a DFT map has no snapshots to replay.'


@dataclasses.dataclass(frozen=True, eq=False)
class ReplayFrames:
    """app.read_results_frames: the replay of a Field tab query (the frames GET /api/results/frames holds)."""
    frames: list          # labelled FieldData per snapshot, folded: the held replay's own list (never modify it)
    unfold: object        # frame -> the frame unfolded as the query asks (the _unfolded rule; identity without unfold)
    color_range: object   # [min, max] over every frame as unfold gives it (frames_range), None without finite values
    labels: list          # each frame's moment as the snapshot slider names it (results_field.snapshot_moment)
    timed: bool           # the snapshots carry no labels: time frames (not modes, sweep points, ...)
    note: str             # why the frames are not unfolded although asked ('' otherwise)


def field_query(body):
    """The parsed Field tab query (namespace physics, component, plane (axis, position) | None, snapshot, kept,
    unfold, live, dft, frequency, intensity) of a body as POST /api/scene/field keeps it; ValueError for a bad
    one."""
    return _field_body(body)


class _ResultsRoutes:
    def __init__(self, app):
        self._state = ResultsState(app)
        self._files = ComparedFiles()
        self._pages = {}                      # page id -> written html path (served at /page/<id>)
        self._page_ids = {}                   # path -> page id (a rewritten page keeps its id)
        self._pages_lock = threading.Lock()
        self._replay = None                          # the prepared replay (_replay_frames): one at a time
        self._replay_lock = threading.Lock()

    def get(self, app, req):
        handlers = {'': self._views, '/field': self._field, '/frames': self._frames, '/frame': self._frame,
                    '/derived': self._derived,
                    '/snapshot_label': self._snapshot_label, '/cut_centres': self._cut_centres,
                    '/colormap': self._colormap}
        return self._dispatch(app, req, handlers, 'GET')

    def post(self, app, req):
        handlers = {'/view': self._view, '/evaluate': self._evaluate, '/compare_file': self._compare_file,
                    '/export_field': self._export_field, '/export_volume': self._export_volume,
                    '/export_figure': self._export_figure, '/export_curves': self._export_curves,
                    '/export_result': self._export_result, '/export_derived': self._export_derived,
                    '/export_html': self._export_html, '/export_profile': self._export_profile,
                    '/keep_adapted_mesh': self._keep_adapted_mesh, '/use_fitted': self._use_fitted}
        return self._dispatch(app, req, handlers, 'POST')

    @staticmethod
    def _dispatch(app, req, handlers, method):
        sub = req.path.rstrip('/')[len(ROUTE_PREFIX):]
        handler = handlers.get(sub)
        if handler is None:
            raise KeyError(f'unknown results route {req.path} ({method}: '
                           f'{", ".join(ROUTE_PREFIX + name for name in sorted(handlers))})')
        try:
            return handler(app, req)
        except _Refused as refused:
            return {'available': False, 'message': str(refused)}

    def page(self, app, req):
        page_id = req.path[len(PAGE_PREFIX):].strip('/')
        with self._pages_lock:
            path = self._pages.get(page_id)
        if path is None:
            raise FileNotFoundError(f'no page {page_id!r}: show it again in the Results Viewer tab')   # 404
        with open(path, 'rb') as handle:
            return 'text/html; charset=utf-8', handle.read()

    # ---- GET /api/results ----
    def _views(self, app, req):
        """Every choice the Results tabs show for the current run: physics / field choices, cut planes, snapshots and
        kept sweep values or runs, the result keys of each tab (hidden tabs: none), far-field / DFT choices, banners."""
        state = self._state
        state.sync()
        bridge = _bridge_snapshot(app)
        self._held_replay(bridge)   # drops a replay of an earlier run
        build, study, spec = bridge.last_build_summary, bridge.last_study_summary, bridge.results_spec
        refusal = _session_refusal(bridge, state)
        results = state.session_results(bridge, refusal)
        with app.doc_lock:
            document = app.document
            generation = app.document_generation
            current = document.results_current(spec)
            names_spec = (spec or document.spec).copy()
            registry = document.registry
            has_derived_values = bool(document.spec.derived_values)
            has_derived_curves = bool(document.spec.derived_curves)
            choices = profile_choices(document.spec)
        with state.lock:
            lost_reason, progress, running = state.lost_reason, state.progress_text, state.running
            live_sweep, wavelength_keys, errors = state.live_sweep, set(state.wavelength_xy_keys), state.result_errors
            shows_results = build is not None or bool(state.results) or bool(state.live_series)
        tabs = tab_keys(build, wavelength_keys)
        sweep = (study or {}).get('sweep') or live_sweep
        reply = {'available': build is not None and spec is not None, 'generation': generation,
                 'busy': bridge.busy, 'running': running,
                 'finished': study is not None, 'progress': progress,
                 'banner': out_of_date_text(spec, lost_reason) if shows_results and not current else '',
                 'tabs': {**{name: bool(keys) for name, keys in tabs.items()},
                          'derived_values': has_derived_values, 'derived_curves': has_derived_curves,
                          'sweep': bool(sweep), 'sectors': bool((study or {}).get('parity_sectors')),
                          'convergence': convergence_report(study) is not None,
                          'estimation': estimation_report(study) is not None,
                          'parameter_study': parameter_study.parameter_study_report(study) is not None},
                 'kept_texts': dict(zip(('caption', 'slider', 'tip'), kept_case_texts(study), strict=True)),
                 'keys': tabs, 'colormaps': [FIELD_DEFAULT_COLORMAP, *COLORMAPS], 'texts': _TEXTS,
                 'derived_series': bool((study or {}).get('derived_series')),
                 'profile_choices': [{'curve': name, 'label': label} for name, label in choices],
                 **_study_views(study, names_spec, state.derived_units(names_spec))}
        if build is None:
            reply.update(message=lost_reason and out_of_date_text(None, lost_reason) or _NO_BUILD, message_error=False,
                         physics=[], fields=[], film_views=[], planes=None, snapshots=None,
                         kept_values=[], far_field={}, dft={})
            return reply
        message = study_finished_text(study) if study is not None else built_text(build)
        if errors:   # replaces the report, in red
            message = 'Some results failed: ' + '; '.join(errors)
        physics_names = list(dict.fromkeys(physics for physics, _info in build.fields))
        primary = next((physics for physics, info in build.fields if info.primary),
                       physics_names[0] if physics_names else None)
        centres = plane_centres(build)
        reply.update(
            message=message, message_error=bool(errors), primary_physics=primary,
            physics=[{'name': name, 'text': physics_text(names_spec, registry, name),
                      'tip': field_list_tip(names_spec, name)} for name in physics_names],
            fields=[{'physics': physics, 'name': info.name, 'text': field_choice_text(info), 'unit': info.unit,
                     'signed': bool(info.signed), 'cmap': info.cmap, 'primary': bool(info.primary)}
                    for physics, info in build.fields],
            film_views=[{'key': key, 'text': f"Helium film '{split_key(key)[0]}': waves, vortices, thickness"}
                        for key in film_view_keys(build.feature_results)],
            planes=None if not centres['z'] else _plane_json(centres),
            snapshots=None if study is None else _snapshots_json(study.get('snapshot_times') or [],
                                                                 study.get('snapshot_labels') or [],
                                                                 study.get('live_snapshot')),
            kept_values=[{'label': label, 'index': index,
                          # of a sweep (the canvas slider asks by them)
                          'parameter': None if index is None or not study.get('sweep') else study['sweep']['parameter'],
                          'value': None if index is None or not study.get('sweep') else float(
                              study['sweep']['values'][index]),
                          'session': index is None or index == last_case(study),
                          'snapshots': None if index is None else _snapshots_json(
                              *kept_snapshot_list(kept_snapshots(study, index)))}
                         for label, index in kept_cases(study)],
            far_field={key: wavelength_labels(results.get(split_key(key))) for key in tabs['far_field']},
            dft={key: {'wavelengths': wavelength_labels(results.get(split_key(key))),
                       'quantities': [list(choice) for choice in dft_intensity_choices(results.get(split_key(key)))]}
                 for key in tabs['dft']})
        return reply

    # ---- GET /api/results/field ----
    def _field(self, app, req):
        """One field's reply (title, colour levels, note; the canvas draws it): the session state (default), snapshot
        `snapshot` (0-based) of the session or of kept sweep value `kept`, live frame `live` (an event id) or DFT map
        `dft` ('physics.feature', freq, quantity); unfold=1 mirrors it."""
        query = _field_query(req)
        bridge = _bridge_snapshot(app)
        field, snapshot_problem = self._read_field(app, bridge, query)
        if snapshot_problem:
            return {'available': False, 'message': snapshot_problem, 'snapshot_problem': True}
        return self._field_json(app, bridge, field, query)

    def _read_field(self, app, bridge, query, native_export=False):
        """(FieldData, '') of a field query, or (None, why a snapshot / cut is not stored); native_export: on its native
        cells where they are kept (the Export data rule)."""
        if query.live is not None:
            payload = self._state.live_frame(query.live)
            if payload is None:
                raise _Refused('That live frame is no longer held: the next one is shown.')
            return _live_field_data(app, payload), ''
        if query.dft is not None:
            _refuse_session(bridge, self._state)
            physics, feature = split_key(query.dft)
            return app.worker_call(dft_field_data, physics, feature, query.frequency, query.intensity), ''
        study = bridge.last_study_summary
        if query.snapshot is None:   # titled with the snapshot holding the live state (labelled_field)
            _refuse_session(bridge, self._state)
            field = app.worker_call(_state_field, query.physics, query.component, query.plane, native_export,
                                    _shown_cut_samples(app))
            return labelled_field(field, study, None), ''
        kept = kept_snapshots(study, query.kept)
        times = (study or {}).get('snapshot_times') or [] if kept is None else kept
        if not 0 <= query.snapshot < len(times):
            raise _Refused(f'No snapshot {query.snapshot + 1}: the run has {len(times)}.')
        problem = stored_snapshot_problem(study, query.physics, query.component, query.snapshot, kept is not None)
        if problem:
            return None, problem
        plane = snapshot_plane(study, query.plane, query.physics, query.snapshot, kept is not None)
        if query.plane is not None and plane is None:
            return None, unstored_cut_message(query.plane[0])
        replay = self._held_replay(bridge, query)
        if replay is not None and query.snapshot < len(replay['frames']):   # the canvas follows a replay
            field = replay['frames'][query.snapshot]
            return field.native_cells() if native_export else field, ''
        key = f'{query.physics}.{query.component}'
        if kept is not None:   # host data of a kept sweep value: no worker call
            from ..model.session import nearest_snapshot_cut
            try:
                field = nearest_snapshot_cut(kept[query.snapshot], key, plane)
            except (KeyError, IndexError) as exc:
                return None, f'This snapshot of the sweep value or run holds no {key}: {error_message(exc)}'
            field = run_labelled(labelled_field(field, study, query.snapshot, kept), study, query.kept)
            return field.native_cells() if native_export else field, ''
        _refuse_session(bridge, self._state)
        field = app.worker_call(_read_snapshot, query.snapshot, key, plane, _shown_cut_samples(app))
        field = labelled_field(field, study, query.snapshot)
        return field.native_cells() if native_export else field, ''

    def read_shown_field(self, body):
        """app.read_results_field: (FieldData unfolded as asked, note) of a Field tab query body {physics, component,
        plane 'axis:m', snapshot, kept, unfold, live, dft, frequency, intensity} with the reads and refusals of GET
        /api/results/field (results.js posts the shown one as 'os:field-shown'). Raises FieldRefused when it cannot be
        read now; ValueError for a bad body. Never call it holding app.doc_lock (worker reads)."""
        app = self._state._app
        query = _field_body(body)
        bridge = _bridge_snapshot(app)
        field, problem = self._read_field(app, bridge, query)
        if problem:
            raise _Refused(problem)
        return self._unfolded(bridge, field, query)

    def read_shown_frames(self, body):
        """app.read_results_frames: ReplayFrames of a Field tab query body (as read_shown_field's) with the frames of
        the Field tab's Play (_replay_frames: the held replay when it matches, else every frame read and held for the
        Field tab too). Unfolding stays per frame (`unfold`: no unfolded copy of every frame is kept); the colour range
        is of the unfolded frames (each unfolded once here, then dropped). Raises FieldRefused when it cannot be read
        now; ValueError for a bad body. Never call it holding app.doc_lock (worker reads)."""
        app = self._state._app
        query = _field_body(body)
        if query.live is not None or query.dft is not None:
            raise _Refused(_NO_REPLAY_TEXT)
        bridge = _bridge_snapshot(app)
        replay = self._replay_frames(app, bridge, query)
        frames = replay['frames']
        times, labels = _snapshot_list(bridge.last_study_summary, query.kept)
        if len(times) != len(frames):   # labelled_field and the slider index snapshots by the same position
            raise RuntimeError(f'replay of {len(frames)} frames for {len(times)} snapshots of '
                               f'{query.physics}.{query.component}')
        rule = self._unfold_rule(bridge, query.physics) if query.unfold else None
        note, color_range = '', replay['range']
        if rule is not None:
            lows, highs = [], []
            for frame in frames:   # one unfolded frame at a time: never every unfolded copy at once
                unfolded, frame_note = rule(frame)
                note = note or frame_note
                part = frames_range([unfolded])
                if part is not None:
                    lows.append(float(part[0]))
                    highs.append(float(part[1]))
            color_range = np.array([min(lows), max(highs)]) if lows else None
        return ReplayFrames(frames, (lambda frame: frame) if rule is None else (lambda frame: rule(frame)[0]),
                            color_range,
                            [snapshot_moment(times, labels, index) for index in range(len(times))],
                            not any(labels), note)

    def replay_count(self, body):
        """app.results_replay_count: (count, timed) of the replay read_shown_frames would give for a Field tab query
        body, without reading a frame (cheap: the summary's snapshot lists); its refusals as FieldRefused."""
        app = self._state._app
        query = _field_body(body)
        if query.live is not None or query.dft is not None:
            raise _Refused(_NO_REPLAY_TEXT)
        bridge = _bridge_snapshot(app)
        self._replay_source(bridge, query)
        times, labels = _snapshot_list(bridge.last_study_summary, query.kept)
        return len(times), not any(labels)

    def _unfolded(self, bridge, field, query):
        """(field unfolded over the mirror faces when asked, note: why not)."""
        if not query.unfold:
            return field, ''
        return self._unfold_rule(bridge, field.physics)(field)

    def _unfold_rule(self, bridge, physics):
        """field -> (field unfolded over the mirror faces of physics, note: why not), the spec and faces resolved once
        (a replay unfolds every frame by it)."""
        from ..core.mirror import unfold_faces, unfold_field
        spec = bridge.results_spec
        if spec is None:
            with self._state._app.doc_lock:
                spec = self._state._app.document.spec.copy()
        try:
            faces = unfold_faces(spec, physics)
        except ValueError as exc:
            note = f'Not unfolded: {exc}'
            return lambda field: (field, note)

        def unfold(field):
            try:
                return unfold_field(field, faces), ''
            except ValueError as exc:   # a field of unknown parity: shown folded, said so
                return field, f'Not unfolded: {exc}'
        return unfold

    def _field_json(self, app, bridge, field, query, color_range=None):
        field, note = self._unfolded(bridge, field, query)
        values, extent, native = display_grid(field)
        spec = bridge.results_spec
        if spec is None:
            with app.doc_lock:
                spec = app.document.spec.copy()
        return {'available': True, 'physics': field.physics, 'component': field.component,
                'shape': list(values.shape),
                'extent': [float(value) for value in extent], 'axes': list(field.axes), 'unit': field.info.shown_unit,
                'label': field.info.label, 'cmap': field.info.cmap,
                'title': field_title(field, spec, _level_text(bridge, field, spec)),
                'levels': field_color_levels(values if native is None else native.values, field.info.signed),
                'fixed_levels': None if color_range is None else field_color_levels(None, field.info.signed,
                                                                                    color_range),
                'export_stem': file_stem(f'{field.physics}.{field.component}'),
                'time': float(field.time), 'time_label': field.time_label,
                'plane': None if field.plane is None else [field.plane[0], float(field.plane[1])],
                'native_shape': None if field.native_shape is None else list(field.native_shape),
                'resampled': native is not None, 'note': note,
                'sweep_value': self._sweep_value(bridge, query)}

    def _sweep_value(self, bridge, query):
        """[[parameter, value], ...] of the shown results of a finished sweep or parameter study
        (results_field.results_case_values: the kept value or run, else the session's), None otherwise; the canvas field
        view draws the geometry at them."""
        study = bridge.last_study_summary
        if not study or query.live is not None:
            return None
        with self._state.lock:
            parameters = None if self._state.parameters is None else dict(self._state.parameters)
        shown = results_case_values(study, query.kept, parameters)
        return None if shown is None else [list(pair) for pair in shown]

    # ---- GET /api/results/frames, frame ----
    def _frames(self, app, req):
        """Prepare the replay of the selected field: every snapshot frame read once and held server-side, with its fixed
        colour limits (frames_range); {count, frame_bytes, message}. The browser then reads the frames one by one (GET
        frame), a bounded window ahead of the shown one."""
        replay = self._replay_frames(app, _bridge_snapshot(app), _field_query(req))
        frames = replay['frames']
        return {'available': True, 'count': len(frames),
                'frame_bytes': int(max(frame.values.nbytes for frame in frames)),
                'message': replay_frames_text(len(frames), '.'.join(replay['key'][:2]))}

    def _frame(self, app, req):
        """Frame `index` of the prepared replay (prepared again when it no longer matches the query or the run):
        a field reply with the replay's fixed colour limits."""
        query = _field_query(req)
        index = _int_query(req, 'index')
        bridge = _bridge_snapshot(app)
        replay = self._replay_frames(app, bridge, query)
        count = len(replay['frames'])
        if index is None or not 0 <= index < count:
            raise ValueError(f'replay frame index must be 0..{count - 1}, got {index}')
        return dict(self._field_json(app, bridge, replay['frames'][index], query, replay['range']), index=index)

    @staticmethod
    def _replay_key(query):
        return query.physics, query.component, query.plane, query.kept

    def _held_replay(self, bridge, query=None):
        """The prepared replay when it belongs to the bridge's run (and to query's field, cut and sweep value), else
        None; one of another run is dropped (its frames are host memory)."""
        with self._replay_lock:
            replay = self._replay
            if replay is None:
                return None
            if replay['build'] is not bridge.last_build_summary or replay['study'] is not bridge.last_study_summary:
                self._replay = None
                return None
        if query is None:
            return replay
        shown = replay['key'], replay['cut_samples']
        return replay if shown == (self._replay_key(query), _shown_cut_samples(self._state._app)) else None

    def _replay_source(self, bridge, query):
        """(kept Snapshots | None: the session's, plane) of a replay query, its refusals raised (no snapshots, the
        field or vertical cut not stored, no session to read the session's snapshots from); reads nothing."""
        study = bridge.last_study_summary
        kept = kept_snapshots(study, query.kept)
        times = ((study or {}).get('snapshot_times') or []) if kept is None else kept
        if not times:
            raise _Refused('No snapshots to replay: run a study with an output interval first.')
        problem = stored_snapshot_problem(study, query.physics, query.component, 'all', kept is not None)
        if problem:
            raise _Refused(problem)
        plane = snapshot_plane(study, query.plane, query.physics, 'all', kept is not None)
        if query.plane is not None and plane is None:
            raise _Refused(unstored_cut_message(query.plane[0]))
        if kept is None:
            _refuse_session(bridge, self._state)
        return kept, plane

    def _replay_frames(self, app, bridge, query):
        """{key, frames (labelled FieldData), range, build, study} of a replay query: the held one, else read."""
        replay = self._held_replay(bridge, query)
        if replay is not None:
            return replay
        study = bridge.last_study_summary
        kept, plane = self._replay_source(bridge, query)
        cut_samples = _shown_cut_samples(app)
        key = f'{query.physics}.{query.component}'
        if kept is not None:
            from ..model.session import nearest_snapshot_cut
            try:
                frames = [nearest_snapshot_cut(snapshot, key, plane) for snapshot in kept]
            except (KeyError, IndexError) as exc:
                raise _Refused(f'Replay failed: {error_message(exc)}') from None
        else:
            frames = app.worker_call(_snapshot_frames, key, plane, cut_samples)
        frames = [labelled_field(frame, study, index, kept) for index, frame in enumerate(frames)]
        if kept is not None:
            frames = [run_labelled(frame, study, query.kept) for frame in frames]
        replay = {'key': self._replay_key(query), 'frames': frames, 'range': frames_range(frames),
                  'build': bridge.last_build_summary, 'study': study, 'cut_samples': cut_samples}
        with self._replay_lock:
            self._replay = replay
        return replay

    # ---- GET /api/results/snapshot_label, cut_centres, colormap ----
    def _snapshot_label(self, app, req):
        query = _field_query(req)
        study = _bridge_snapshot(app).last_study_summary
        kept = kept_snapshots(study, query.kept)
        if kept is None:
            times, labels = (study or {}).get('snapshot_times') or [], (study or {}).get('snapshot_labels') or []
        else:
            times, labels, _live = kept_snapshot_list(kept)
        index = _int_query(req, 'index') or 0
        fps = min(max(_int_query(req, 'fps') or 10, FPS_RANGE[0]), FPS_RANGE[1])
        return {'text': snapshot_label(times, labels, index, study, query.physics, query.component, query.plane,
                                       kept is not None),
                'rate': replay_rate_text([float(time) for time in times], fps) if times else ''}

    def _cut_centres(self, app, req):
        """Cut positions of a physics' own mesh (3D, several meshes: Session.cut_centers)."""
        physics = _query(req, 'physics')
        bridge = _bridge_snapshot(app)
        _refuse_session(bridge, self._state)
        centres = app.worker_call(lambda session: {axis: [float(value) for value in session.cut_centers(axis, physics)]
                                                   for axis in 'xyz'})
        return {'available': True, 'planes': _plane_json(centres)}

    def _colormap(self, app, req):
        name = _query(req, 'name')
        if name is None:
            raise ValueError('GET /api/results/colormap needs name=')
        return 'application/octet-stream', colormap_table(name).tobytes()

    # ---- derived values ----
    def _derived(self, app, req):
        return self._derived_reply(app)

    def _derived_reply(self, app):
        """Derived values rows (app_state.results_field.derived_rows over the stored values; references over the
        curve parameters, None without a session)."""
        bridge = _bridge_snapshot(app)
        state = self._state
        state.sync()
        with app.doc_lock:
            spec = app.document.spec.copy()
            registry = app.document.registry
        with state.lock:
            stored = dict(state.derived_values)
            parameters = None if bridge.results_spec is None else (
                dict(state.parameters) if state.parameters is not None else None)
        if parameters is None and bridge.results_spec is not None:
            parameters = state.curve_parameters(bridge, spec)
        rows = derived_rows(spec, registry, stored, parameters, state.derived_units(spec), derived_operation_text)
        return {'available': True, 'rows': [{'texts': list(texts), 'tips': {str(column): tip for column, tip in
                                                                            tips.items() if tip}}
                                            for texts, tips, _numbers in rows]}

    def _evaluate(self, app, req):
        bridge = _bridge_snapshot(app)
        if bridge.last_build_summary is None:
            raise _Refused('No results yet: build or compute first.')
        _refuse_session(bridge, self._state)
        with app.doc_lock:   # the document's current definitions (copies: evaluated outside the lock)
            spec = app.document.spec.copy()
        values = app.worker_call(evaluate_derived_with_definitions, spec.run_values(), spec.run_curves())
        values.update(evaluate_across_sweep(spec, bridge.results_spec, bridge.last_study_summary))
        with self._state.lock:
            self._state.derived_values = dict(values)
        return self._derived_reply(app)

    # ---- curve views ----
    def _view(self, app, req):
        body = req.json or {}
        bridge = _bridge_snapshot(app)
        refusal = _session_refusal(bridge, self._state)
        context = self._context(app, bridge, refusal)
        compared, files = self._files.resolve(body.get('compared'))
        return view_payload(app, build_view(context, body), compared, files,
                            celsius=app.app_settings.plot_style('curve_plot_style').temperature_unit == 'C')

    def _context(self, app, bridge, refusal):
        """results_views.build_context with the Field tab's read (a drawn line profile reads the field it was drawn
        on: unfolded as shown)."""
        def read_field(body):
            try:
                return self.read_shown_field(body)[0]
            except _Refused as refused:
                raise ProfileRefused(str(refused)) from None
        return build_context(app, self._state, bridge, refusal, read_field)

    def _compare_file(self, app, req):
        """Compare data choices of a curve data file: [{label, plot (None = all), tag}] (tags unique against tags)."""
        body = req.json or {}
        path = body.get('path')
        if not path:
            raise ValueError('compare_file needs path=')
        try:
            stem, choices = compared_file_choices(path, set(body.get('tags') or []))
        except (OSError, ValueError) as exc:
            raise _Refused(f'Compare data: {error_message(exc)}') from None
        return {'available': True, 'stem': stem,
                'choices': [{'label': label, 'plot': plot, 'tag': tag} for label, plot, tag in choices]}

    # ---- exports ----
    def _export_metadata(self, app, bridge):
        """(model title, parameters) of the session the results come from; None once the worker holds none."""
        spec = bridge.results_spec
        if spec is None:
            return None
        with app.doc_lock:
            document_spec = app.document.spec.copy()
        return spec.title, self._state.curve_parameters(bridge, document_spec)

    def _export_curves(self, app, req):
        """Export curve data of the shown plot (NPZ / CSV) or of every plot (NPZ) of a view request."""
        from ..io.model_io import export_curve_plots
        body = req.json or {}
        path = _export_path(body, _TABLE_SUFFIXES if not body.get('all') else _TABLE_SUFFIXES[:1])
        bridge = _bridge_snapshot(app)
        context = self._context(app, bridge, _session_refusal(bridge, self._state))
        view = build_view(context, body['request'])
        if body.get('all'):
            plots = {name: xy for name, xy in view.plots if xy is not None}
        else:
            shown = dict(view.plots).get(body.get('plot'))
            plots = {} if shown is None else {body.get('plot') or 'plot': shown}
        try:
            exported, title = curve_data_export(plots, self._export_metadata(app, bridge), view.empty_text)
        except ValueError as exc:
            raise _Refused(str(exc)) from None
        _write(lambda target: export_curve_plots(exported, target, model=title), path)
        return {'available': True, 'message': f'Curve data written to {path}', 'path': path}

    def _write_result(self, app, bridge, result, path):
        from ..io.model_io import export_result
        metadata = self._export_metadata(app, bridge)
        if metadata is not None:   # Compare data and readers tell runs apart by these
            result = dict(result, model=metadata[0], parameters=metadata[1])
        _write(lambda target: export_result(result, target), path)
        return {'available': True, 'message': f'Result written to {path}', 'path': path}

    def _export_result(self, app, req):
        """Raw result export of one fetched result (else its live preview, refused while decimated)."""
        body = req.json or {}
        path = _export_path(body, _TABLE_SUFFIXES)
        key = split_key(body['key'])
        bridge = _bridge_snapshot(app)
        state = self._state
        results = state.session_results(bridge, _session_refusal(bridge, state))
        result = results.get(key)
        if result is None:
            with state.lock:
                result = state.live_series.get(key)
        problem = raw_result_problem(key_text(key), result)
        if problem:
            raise _Refused(problem)
        return self._write_result(app, bridge, result, path)

    def _export_derived(self, app, req):
        """The Derived values table as a 'table' result: the values of the last Evaluate / run."""
        path = _export_path(req.json or {}, _TABLE_SUFFIXES)
        bridge = _bridge_snapshot(app)
        with app.doc_lock:
            spec = app.document.spec.copy()
            registry = app.document.registry
        with self._state.lock:
            stored = dict(self._state.derived_values)
        parameters = None if bridge.results_spec is None else self._state.curve_parameters(bridge, spec)
        try:
            table = derived_export_table(derived_rows(spec, registry, stored, parameters,
                                                      self._state.derived_units(spec), derived_operation_text))
        except ValueError as exc:
            raise _Refused(str(exc)) from None
        return self._write_result(app, bridge, table, path)

    def _export_field(self, app, req):
        """Export data of the shown field (io.model_io.export_field): the session state again on its native cells
        when the shown one was resampled (not unfolded), else the field as shown."""
        from ..io.model_io import export_field
        body = req.json or {}
        path = _export_path(body, _TABLE_SUFFIXES)
        query = _field_body(body)
        bridge = _bridge_snapshot(app)
        native = query.live is None and query.dft is None and not query.unfold
        field, problem = self._read_field(app, bridge, query, native_export=native)
        if problem:
            raise _Refused(problem)
        field, _note = self._unfolded(bridge, field, query)
        _write(lambda target: export_field(field, target), path)
        return {'available': True, 'message': field_export_text(field, path), 'path': path}

    def _export_volume(self, app, req):
        """3D: the selected field of the current state on every window cell (Session.volume, export_volume)."""
        from ..io.model_io import export_volume
        body = req.json or {}
        path = _export_path(body, _TABLE_SUFFIXES[:1])
        bridge = _bridge_snapshot(app)
        if bridge.last_build_summary is None or not plane_centres(bridge.last_build_summary)['z']:
            raise _Refused('Volume export needs a built 3D model: build it and select a field first.')
        if bridge.busy:
            raise _Refused('Volume export reads the current state: wait until the running job has finished.')
        _refuse_session(bridge, self._state)
        physics, component = body['physics'], body['component']
        volume = app.worker_call(lambda session: session.volume(component, physics))
        _write(lambda target: export_volume(volume, target), path)
        return {'available': True, 'message': volume_export_text(volume, path), 'path': path}

    def _export_figure(self, app, req):
        """Export figure of the shown field map (web.plot_export.save_field_figure: matplotlib, the canvas plot
        style)."""
        from .plot_export import save_field_figure
        body = req.json or {}
        path = _export_path(body, _PLOT_SUFFIXES)
        query = _field_body(body)
        bridge = _bridge_snapshot(app)
        field, problem = self._read_field(app, bridge, query)
        if problem:
            raise _Refused(problem)
        field, _note = self._unfolded(bridge, field, query)
        spec = bridge.results_spec
        if spec is None:
            with app.doc_lock:
                spec = app.document.spec.copy()
        cmap = body.get('cmap') or field.info.cmap
        levels = body.get('levels')
        if not (isinstance(levels, list) and len(levels) == 2):
            raise ValueError('export_figure needs levels=[low, high] (the shown colour limits)')
        limits = body.get('limits') or {}   # the Figure box's, as strings: canvas.js colorQuery {low?, high?, log?}
        celsius = app.app_settings.plot_style('canvas_plot_style').temperature_unit == 'C' and limits.get('log') != '1'
        title = field_title(field, spec, _level_text(bridge, field, spec), zero=shown_zero(field, celsius))
        save_field_figure(app, path, field, title, cmap,
                          [float(value) for value in levels], body.get('view') or {},
                          fixed_low=_color_limit(limits, 'low'), fixed_high=_color_limit(limits, 'high'),
                          color_log=limits.get('log') == '1')
        return {'available': True, 'message': f'Figure written to {path}', 'path': path}

    # ---- POST /api/results/export_html {what | field, dft?, kept?, physics?, fields?} ----
    def _export_html(self, app, req):
        """Write the Results Viewer tab's page (api.export_session_html on the worker) and serve it at /page/<id> (the
        tab's iframe); a mode page past MODE_PAGE_ASK_BYTES comes back unwritten with its groups to choose
        (result_pages.mode_page_groups) unless `fields` names the groups to keep. field: 'physics.component', or a film
        view's key (film_views of /api/results). The page is written to result_pages.page_path, never to a path
        from the request."""
        body = req.json or {}
        if 'path' in body:
            raise ValueError('export_html takes no path: the page is written beside the model file (page_path)')
        bridge = _bridge_snapshot(app)
        if bridge.busy:
            raise _Refused('Nothing to show in the viewer while a job runs: wait until it finishes.')
        spec, build, study = bridge.results_spec, bridge.last_build_summary, bridge.last_study_summary
        if spec is None or build is None or study is None:
            reason = study_lost_reason(study)
            raise _Refused(out_of_date_text(None, reason) if reason else
                           'Nothing to show in the viewer: compute first, then show a field.')
        field_key = body.get('field')
        film_keys = film_view_keys(build.feature_results)
        what = body.get('what') or (field_key if field_key in film_keys else None) or (
            page_target(build.feature_results, *split_key(field_key, 'physics.component'), body.get('dft'), film=False)
            if field_key else None)
        if not what:
            raise ValueError("export_html needs what='physics.component' | 'physics.feature' or field=")
        mode_keys = set(mode_shape_keys(build.feature_results))
        kept = body.get('kept')
        if what in mode_keys and not study.get('parameter_study'):
            kept = None   # a mode page holds every sweep value already
        if kept is not None:
            if what in film_keys:
                raise _Refused('The film view is kept of the last sweep value or run only: choose the current results.')
            if what != field_key:
                raise _Refused('DFT maps are kept of the last sweep value or run only: choose the current results.')
            if not kept_snapshots(study, int(kept)):
                raise _Refused('That sweep value or run has no kept fields: choose another one.')
            kept = int(kept)
            problem = stored_snapshot_problem(study, *split_key(field_key), 'all', True)
            if problem:
                raise _Refused(problem)
        fields = body.get('fields')
        size_cap = MODE_PAGE_ASK_BYTES if what in mode_keys and fields is None else None
        with app.doc_lock:
            model_file = app.document.path
            log_entries = list(app.job_log)   # the page shows the job log
        path = os.path.abspath(page_path(model_file, what))
        physics, cut_samples = body.get('physics'), _shown_cut_samples(app)

        def export(session):
            session.cut_samples = cut_samples
            from ..api import export_session_html
            from ..viz.mode_player import ModePageTooLarge
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                return export_session_html(path, what, spec, session, build, study, log_entries, model_file,
                                           physics=physics, fields=fields, max_bytes=size_cap, **({'run': kept} if study.get('parameter_study')
                                                                  else {'sweep_index': kept}))
            except ModePageTooLarge as too_large:   # nothing written: the browser chooses the groups
                return {str(name): int(size) for name, size in too_large.sizes.items()}
        written = app.worker_call(export)
        if isinstance(written, dict):
            intro, groups = mode_page_groups(written)
            return {'available': True, 'too_large': True, 'what': what, 'title': MODE_PAGE_TITLE, 'intro': intro,
                    'groups': [{'group': group, 'text': text, 'bytes': size, 'checked': group in MODE_DEFAULT_GROUPS}
                               for group, text, size in groups],
                    'totals': _mode_totals(written, [group for group, _text, _size in groups])}
        with self._pages_lock:
            page_id = self._page_ids.get(written)
            if page_id is None:
                page_id = str(len(self._pages) + 1)
                self._page_ids[written], self._pages[page_id] = page_id, written
        label = '' if kept is None else next(text for text, index in kept_cases(study) if index == kept)
        return {'available': True, 'too_large': False, 'what': f'{what}, {label}' if label else what,
                'path': written, 'page_id': page_id,
                'url': f'{PAGE_PREFIX}{page_id}'}


    # ---- Line profile, Convergence, Estimation ----
    def _export_profile(self, app, req):
        """Raw profile… of a Line profile view request (export_result of profile_result)."""
        body = req.json or {}
        path = _export_path(body, _TABLE_SUFFIXES)
        bridge = _bridge_snapshot(app)
        context = self._context(app, bridge, _session_refusal(bridge, self._state))
        try:
            profile = line_profile(context, body.get('request') or {})
        except ProfileRefused as refused:
            raise _Refused(str(refused)) from None
        if profile is None:
            raise _Refused(NO_PROFILE)
        return self._write_result(app, bridge, profile_result(profile)[0], path)

    def _keep_adapted_mesh(self, app, req):
        """'Keep adapted mesh' (document.keep_adapted_meshes of the last study's convergence report)."""
        report = convergence_report(_bridge_snapshot(app).last_study_summary)
        if not can_keep_adapted_meshes(report):
            raise _Refused('Keep adapted mesh: the last study has no refined mesh level.')
        try:
            with app.doc_lock:
                names = app.document.keep_adapted_meshes(report.get('adapted_meshes') or [])
        except USER_EDIT_ERRORS as exc:
            raise _Refused(f'Keep adapted mesh: {error_message(exc)}') from None
        return {'available': True, 'message': keep_adapted_mesh_text(names)}

    def _use_fitted(self, app, req):
        """'Use fitted values' (results_study.use_fitted_values: one 'parameters' edit)."""
        report = estimation_report(_bridge_snapshot(app).last_study_summary)
        try:
            with app.doc_lock:
                message = use_fitted_values(app.document, report)
        except USER_EDIT_ERRORS as exc:
            raise _Refused(f'{results_study.USE_FITTED_LABEL}: {error_message(exc)}') from None
        return {'available': True, 'message': message}


def _study_views(study, spec, units):
    """Parity sectors, Convergence, Estimation and Parameter study tab contents of a study summary (app_state
    results_text / results_study / parameter_study), the refinement level line and the adapted meshes of the last
    level (OS 'results_meshes')."""
    sectors_info, sectors_headers, sectors_rows = sectors_table(study)
    report = convergence_report(study)
    convergence_text, convergence_color = convergence_info(report)
    headers, rows = convergence_table(report, spec)
    _level_spec, adapted = adapted_level_spec(spec, report)
    estimation = estimation_report(study)
    estimation_text, estimation_color = estimation_state_text(estimation)
    spread = parameter_study.parameter_study_report(study)
    spread_text, spread_color = parameter_study.parameter_study_info(spread)
    return {'level_label': level_label_text(study, spec),
            'sectors': {'info': sectors_info, 'headers': sectors_headers, 'rows': sectors_rows},
            'convergence': {'info': convergence_text, 'color': convergence_color, 'headers': headers, 'rows': rows,
                            'richardson': richardson_text(report), 'can_keep': can_keep_adapted_meshes(report)},
            'results_meshes': {'level': last_level(report) if adapted else 0, 'meshes': adapted,
                               'text': results_level_text(report) if adapted else ''},
            'estimation': {'info': estimation_text, 'color': estimation_color,
                           'statistics': estimation_statistics_text(estimation),
                           'parameters': estimation_parameter_rows(estimation),
                           'data': estimation_data_rows(estimation),
                           'can_use': bool(estimation and estimation.get('fitted'))},
            'parameter_study': {'info': spread_text, 'color': spread_color,
                                'statistics': parameter_study.statistics_rows(spread, units),
                                'sensitivity': parameter_study.sensitivity_rows(spread),
                                'unused': parameter_study.unused_run_rows(spread)}}


# ---- helpers ----
def _bridge_snapshot(app):
    """results_spec, last_build_summary, last_study_summary and busy of app.bridge_state read together under doc_lock
    (the pump changes them under it): one consistent view of the last job's results. A session of the model before
    the last New / Open reads as none (WorkerJobs.results_stale); the summary of a run whose session closed is kept
    (ResultsState.closed_study)."""
    with app.doc_lock:
        state = app.bridge_state
        if state.results_stale:
            return types.SimpleNamespace(results_spec=None, last_build_summary=None, last_study_summary=None,
                                         busy=bool(state.busy))
        study = state.last_study_summary
        closed = app.results_state.closed_study
        if study is None and closed is not None and closed[0] is state.last_build_summary:
            study = closed[1]   # its session closed: the bridge dropped the summary, the views keep it
        return types.SimpleNamespace(results_spec=state.results_spec, last_build_summary=state.last_build_summary,
                                     last_study_summary=study, busy=bool(state.busy))


def _snapshot_list(study, kept_index):
    """(times, labels) of the session's snapshots (kept_index None) or of kept sweep value kept_index's."""
    kept = kept_snapshots(study, kept_index)
    if kept is None:
        return (study or {}).get('snapshot_times') or [], (study or {}).get('snapshot_labels') or []
    times, labels, _live = kept_snapshot_list(kept)
    return times, labels


def _level_text(bridge, field, spec):
    """'mesh refinement level k' of a field on a refined level's mesh, '' otherwise (the canvas title's level)."""
    return results_level_text(convergence_report(bridge.last_study_summary), field_mesh_name(field, spec))


def _session_refusal(bridge, state):
    """Why no session can be read now (none, lost, a job running), None when one can."""
    if bridge.results_spec is None or bridge.last_build_summary is None:
        with state.lock:
            reason = study_lost_reason(bridge.last_study_summary) or state.lost_reason
        return out_of_date_text(None, reason) if reason else _NO_BUILD
    if bridge.busy:
        return _BUSY
    return None


def _refuse_session(bridge, state):
    refusal = _session_refusal(bridge, state)
    if refusal is not None:
        raise _Refused(refusal)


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


def _plane_value(text):
    """(axis, position) of 'axis:position', None for none."""
    if text is None:
        return None
    axis, _, position = str(text).partition(':')
    if axis not in ('x', 'y', 'z') or not position:
        raise ValueError(f"plane must be 'x' | 'y' | 'z':position in m, got {text!r}")
    return axis, float(position)


def _flag(value):
    return value in (True, 1, '1', 'true')


def _field_values(get):
    """The field query of get(name) (query or body reader)."""
    def integer(name):
        value = get(name)
        return None if value in (None, '') else int(value)
    live = get('live')
    query = types.SimpleNamespace(physics=get('physics'), component=get('component'), plane=_plane_value(get('plane')),
                                  snapshot=integer('snapshot'), kept=integer('kept'), unfold=_flag(get('unfold')),
                                  live=None if live in (None, '') else str(live),
                                  dft=get('dft') or None, frequency=integer('frequency') or 0,
                                  intensity=get('intensity') or 'intensity')
    if query.live is None and query.dft is None and (not query.physics or not query.component):
        raise ValueError('a field read needs physics= and component= (or live= / dft=)')
    return query


def _field_query(req):
    return _field_values(lambda name: _query(req, name))


def _field_body(body):
    return _field_values(lambda name: body.get(name))


def _plane_json(centres):
    """{axes: [{axis, text}], positions: {axis: [{text, position}]}, start: axis of the first cut shown} of the
    cut-plane choices."""
    from ..model.field_data import layer_axis
    return {'start': layer_axis([len(centres.get(axis) or ()) for axis in 'xyz']) or 'z',
            'axes': [{'axis': axis, 'text': PLANE_AXIS_LABELS[axis]} for axis in 'xyz' if centres.get(axis)],
            'positions': {axis: [{'text': text, 'position': position} for text, position in
                                 plane_choices(centres, axis)] for axis in 'xyz'}}


def _snapshots_json(times, labels, live):
    """Snapshot slider data: count and start index (labels and replay rates: GET snapshot_label)."""
    return {'count': len(times), 'start': snapshot_start([float(time) for time in times], live)}




def _mode_totals(sizes, groups):
    """{'g1,g2': total text} of every subset of the mode page groups (the ask shows the chosen total)."""
    from itertools import combinations
    from ..app_state.result_pages import mode_page_total_text
    totals = {}
    for count in range(len(groups) + 1):
        for chosen in combinations(groups, count):
            totals[','.join(chosen)] = mode_page_total_text(sizes, list(chosen))
    return totals


def _export_path(body, suffixes):
    """Absolute export path of body['path'] ending in one of suffixes (ValueError otherwise)."""
    path = body.get('path')
    if not path or not isinstance(path, str):
        raise ValueError('an export needs path=')
    path = os.path.abspath(path)
    if os.path.splitext(path)[1].lower() not in suffixes:
        raise ValueError(f"Export file {path}: the name must end in {', '.join(suffixes)}.")
    return path


def _color_limit(limits, side):
    """A colour limit the user typed in the Figure box (limits: {'low' | 'high': text}), None without one."""
    text = str(limits.get(side, '')).strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise ValueError(f'the {side} colour limit must be a finite number, got {text!r}')
    return value


def _write(write, path):
    """write(path); EXPORT_ERRORS -> 'Export failed: ...' (400)."""
    try:
        write(path)
    except EXPORT_ERRORS as exc:
        raise ValueError(f'Export failed: {error_message(exc)}') from exc


def _live_field_data(app, payload):
    """FieldData of a live_frame event payload (jsonify.field_payload) from its stored arrays; an evicted array is
    refused (the next frame is shown). Nested dataclasses (info, reduction, a display image) are rebuilt as such."""
    from ..core.renderer import FieldInfo
    from ..model.field_data import FieldData
    from ..viz.display_reduce import DisplayReduction

    def array(reference):
        stored = app.arrays.get(reference[ARRAY_KEY])
        if stored is None:
            raise _Refused('That live frame is no longer held: the next one is shown.')
        return stored

    def value(item):
        if isinstance(item, dict) and ARRAY_KEY in item:
            return array(item)
        if isinstance(item, list):
            return tuple(value(part) for part in item)
        return item

    def field_data(values, meta):
        built = {'values': values}
        for item in dataclasses.fields(FieldData):
            if item.name == 'values' or item.name not in meta:
                continue
            part = meta[item.name]
            if item.name == 'info':
                built['info'] = FieldInfo(**{key: value(entry) for key, entry in part.items()})
            elif item.name == 'reduction' and part is not None:
                built['reduction'] = DisplayReduction(**{key: value(entry) for key, entry in part.items()})
            elif item.name == 'display' and part is not None:   # to_jsonable sent its values as an array reference
                built['display'] = field_data(array(part['values']), part)
            else:
                built[item.name] = value(part)
        return FieldData(**built)
    return field_data(array({ARRAY_KEY: payload['id']}), payload['meta'])
