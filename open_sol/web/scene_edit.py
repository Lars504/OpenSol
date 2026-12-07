"""Model canvas edits of the browser (gui.canvas_interaction without Qt): the canvas tools, Add object kinds, the select
tool's click, the draw tools and the editable ROI of the current object. Every rule is app_state.canvas_edit's;
canvas.js keeps the tool state machine, drags ROI handles / rubber bands locally and commits once on release.

Routes (registered by scene_api; every one takes scene_api's view query, so the edit uses the shown layer / view):
  GET  /api/scene/tools        {tools: [{name, label, view (canvas_edit.tool_view: the only view it is offered in,
                               null = every view), refusal {mode: hint ('' = allowed)}, shape tools also
                               canvas_draw_shapes.tool_entry's fields (scene_draw.with_shape_tools)}], snap
                               (snap_settings), toolbar, drag_tools,
                               draw_tools, min_drag_px,
                               profile_needs_field (the hint of a refused Line profile tool), add_object:
                               [{kind, label, summary, composite}] (Geometry > Add object for the model's dimension),
                               texts: {view_tip, layer_tip, cut_tip, ...: canvas_texts' control tooltips},
                               preview_export_suffixes (the 3D preview's Export image types),
                               plot_export_suffixes (Export plot: results_plots.PLOT_FILE_TYPES)}
  POST /api/scene/click        {x, y [m], px, py [m per CSS pixel], control, shift, double}: a select-tool click
                               (canvas_edit.select_at; side-view double click: {layer} the Top view shows next,
                               canvas_model.picked_layer) -> {hint: null (keep) | '' (clear) | text, layer?}
  GET  /api/scene/draw_preview ?kind=&x0=&y0=&x1=&y1= [m] &px=&py=&free=1: rubber band of a drag tool ->
                               {points [[x, y]] [m], valid}
  POST /api/scene/draw         {kind, start, end [m] (drag tools) | position (point) | vertices (polygon), px, py,
                               free}: add the drawn object in the shown layer -> {ok, name} | {ok: false, error}
                               (a refused or degenerate shape: error is the canvas hint)
  POST /api/scene/roi_commit   {name, kind, geometry [m] (canvas_edit.roi_geometry keys), px, py, free}: one
                               undoable edit with the read-back params (half-pixel keep, to_si rounding, line snap)
                               -> {ok} | {ok: false, error}
  POST /api/scene/delete       {}: the canvas Del key, Edit > Delete node (canvas_edit.delete_target: the geometry
                               group, else the estimation node off, else the current node) -> {ok} | {ok: false,
                               error} (refused: the status-bar text, also broadcast as a notice)
Pixels: px / py are metres per CSS pixel along u / v (equal unless 'Stretch z'); canvas_edit takes scene units
(divided by model.scale here). The model edited is the one evaluated for the request; an edit after the document
moved on is refused (the client reloads)."""
import math

from ..app_state.canvas_edit import (CANVAS_TOOLS, DRAG_TOOLS, DRAW_TOOLS, MIN_DRAG_PX, TOOLBAR_TOOLS,
                                     add_drawn_object, add_object_kinds, commit_roi, delete_target, drawn_shape,
                                     point_params, polygon_params, roi_target, select_at, tool_refusal, tool_view)
from ..app_state.canvas_model import MODES, picked_layer
from ..app_state import canvas_texts
from ..app_state.canvas_texts import PROFILE_NEEDS_FIELD_TEXT, SIDE_VIEW_EDIT_HINT
from ..app_state.result_pages import RESULTS_VIEWER_TIP
from ..app_state.results_plots import PLOT_FILE_TYPES
from ..model.expressions import error_message
from . import scene_api, scene_draw

_STALE = 'The model changed while editing: try again.'
# tooltips and fixed texts of the canvas and 3D preview controls (the Qt widgets'; canvas.js shows them as given)
_TEXTS = {'viewer_tip': RESULTS_VIEWER_TIP, **{name.lower(): getattr(canvas_texts, name) for name in (
    'VIEW_TIP', 'LAYER_TIP', 'CUT_TIP', 'STRETCH_TIP', 'PREVIEW_TIP', 'PREVIEW_STRETCH_TIP',
    'PREVIEW_PLANES_TIP', 'PREVIEW_RESET_TIP', 'PREVIEW_EXPORT_TIP', 'PREVIEW_NOTHING_TEXT', 'CANVAS_NOTHING_TEXT',
    'NO_FIELD_TEXT')}}


def register(app):
    app.route('GET', '/api/scene/tools', _get_tools, exact=True)
    app.route('POST', '/api/scene/click', _post_click, exact=True)
    app.route('GET', '/api/scene/draw_preview', _get_draw_preview, exact=True)
    app.route('POST', '/api/scene/draw', _post_draw, exact=True)
    app.route('POST', '/api/scene/roi_commit', _post_roi_commit, exact=True)
    app.route('POST', '/api/scene/delete', _post_delete, exact=True)


def _get_tools(app, _req):
    with app.doc_lock:
        kinds = add_object_kinds(app.document.spec)
        dimensions = 3 if app.document.spec.is_3d else 2
    # the shape tools (scene_draw: canvas_draw_shapes' CAD-style catalogue) merged in, with the snap constants
    return {**scene_draw.with_shape_tools([{'name': name, 'label': label, 'view': tool_view(name), 'refusal': {
                mode: tool_refusal(name, mode) for mode in MODES}} for name, label in CANVAS_TOOLS], dimensions),
            'toolbar': list(TOOLBAR_TOOLS),
            'drag_tools': sorted(DRAG_TOOLS), 'draw_tools': sorted(DRAW_TOOLS), 'min_drag_px': MIN_DRAG_PX,
            'profile_needs_field': PROFILE_NEEDS_FIELD_TEXT, 'texts': _TEXTS,
            'preview_export_suffixes': [suffix for _, suffix in canvas_texts.PREVIEW_EXPORT_TYPES],
            'plot_export_suffixes': [suffix for _, suffix in PLOT_FILE_TYPES],
            'add_object': [{'kind': kind.name, 'label': kind.label, 'summary': kind.summary or '',
                            'composite': bool(kind.composite)} for kind in kinds]}


# ---- request values ----
def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number, got {value!r}')
    return float(value)


def _point(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name} must be [x, y], got {value!r}')
    return _number(value[0], f'{name}[0]'), _number(value[1], f'{name}[1]')


def _pixels(body):
    """(px, py) metres per CSS pixel, both > 0."""
    px, py = _number(body.get('px'), 'px'), _number(body.get('py'), 'py')
    if not (px > 0.0 and py > 0.0):
        raise ValueError(f'px / py (metres per pixel) must be > 0, got {px:g}, {py:g}')
    return px, py


def _body(req):
    if not isinstance(req.json, dict):
        raise ValueError('expected a JSON object body')
    return req.json


def _edited_model(app, req):
    """(model, view) evaluated for the request, refused (None) when the shown view has no valid model."""
    shown = scene_api._shown(app, scene_api._view_query(req))
    return shown.model, shown.view


def _current(app, model) -> bool:
    """Under doc_lock: True when `model` was evaluated from the document as it is now."""
    return model.revision == app.document.revision


# ---- select tool ----
def _post_click(app, req):
    body = _body(req)
    x, y = _number(body.get('x'), 'x'), _number(body.get('y'), 'y')
    px, py = _pixels(body)
    model, view = _edited_model(app, req)
    if model.size_x is None or view.mode == 'field':   # field-view clicks never edit the model
        return {'hint': None}
    if body.get('double'):   # a double click must not toggle twice; side views: it picks the Top view's layer
        if model.view == 'xy':
            return {'hint': None}
        layer = picked_layer(model, y)
        return {'hint': None, 'layer': None if layer is None else [float(layer[0]), float(layer[1])]}
    with app.doc_lock:
        if not _current(app, model):
            return {'hint': _STALE}
        try:
            hint = select_at(app.document, model, x, y, max(px, py), bool(body.get('control')),
                             bool(body.get('shift')))
        except ValueError as exc:
            app.broadcast('notice', {'text': str(exc)})
            return {'hint': str(exc)}
    return {'hint': hint}


# ---- draw tools ----
def _get_draw_preview(app, req):
    query = req.query or {}
    kind = query.get('kind')
    if kind not in DRAG_TOOLS:
        raise ValueError(f'kind must be one of {", ".join(sorted(DRAG_TOOLS))}, got {kind!r}')
    start = (scene_api._float_query(req, 'x0'), scene_api._float_query(req, 'y0'))
    end = (scene_api._float_query(req, 'x1'), scene_api._float_query(req, 'y1'))
    px, py = _pixels({'px': scene_api._float_query(req, 'px'), 'py': scene_api._float_query(req, 'py')})
    model, _ = _edited_model(app, req)
    if model.size_x is None:
        return {'points': [], 'valid': False}
    scale = model.scale
    params, preview = drawn_shape(model, kind, (start[0] / scale, start[1] / scale), (end[0] / scale, end[1] / scale),
                                  query.get('free') in ('1', 'true'), min(px, py) / scale)
    return {'points': (preview * scale).tolist(), 'valid': params is not None}


def _post_draw(app, req):
    """Add a drawn object (gui.canvas_interaction: _handle_drag finish, point click, _finish_polygon)."""
    body = _body(req)
    kind = body.get('kind')
    if kind not in DRAW_TOOLS:
        raise ValueError(f'kind must be one of {", ".join(sorted(DRAW_TOOLS))}, got {kind!r}')
    px, py = _pixels(body)
    model, view = _edited_model(app, req)
    if model.size_x is None:
        return {'ok': False, 'error': 'The model has no valid domain to draw in.'}
    if view.mode != 'geometry':
        return {'ok': False, 'error': 'Drawing happens in the geometry view.'}
    if model.view != 'xy':   # side views do not draw (v1)
        return {'ok': False, 'error': SIDE_VIEW_EDIT_HINT}
    scale, pixel = model.scale, min(px, py) / model.scale
    if kind == 'point':
        x, y = _point(body.get('position'), 'position')
        params = point_params(model, (x / scale, y / scale), pixel)
    elif kind == 'polygon':
        vertices = body.get('vertices')
        if not isinstance(vertices, list):
            raise ValueError('polygon needs vertices [[x, y], ...]')
        points = [_point(vertex, 'vertex') for vertex in vertices]
        params, message = polygon_params(model, [(x / scale, y / scale) for x, y in points], pixel)
        if params is None:
            return {'ok': False, 'error': message}
    else:
        start, end = _point(body.get('start'), 'start'), _point(body.get('end'), 'end')
        params, _ = drawn_shape(model, kind, (start[0] / scale, start[1] / scale), (end[0] / scale, end[1] / scale),
                                bool(body.get('free')), pixel)
        if params is None:
            return {'ok': False, 'error': ''}   # degenerate: nothing added, nothing to say (as the Qt canvas)
    with app.doc_lock:
        if not _current(app, model):
            return {'ok': False, 'error': _STALE}
        try:
            name = add_drawn_object(app.document, model, kind, params)
        except ValueError as exc:
            app.broadcast('notice', {'text': str(exc)})
            return {'ok': False, 'error': str(exc)}
    return {'ok': True, 'name': name}


# ---- ROI ----
def _post_roi_commit(app, req):
    """One undoable edit of the current object from its dragged ROI handles (gui.canvas_interaction._commit_roi)."""
    body = _body(req)
    name, kind, geometry = body.get('name'), body.get('kind'), body.get('geometry')
    if not isinstance(name, str) or not isinstance(kind, str) or not isinstance(geometry, dict):
        raise ValueError('roi_commit needs {name, kind, geometry, px, py}')
    px, py = _pixels(body)
    model, view = _edited_model(app, req)
    if model.size_x is None:
        return {'ok': False, 'error': _STALE}
    scale = model.scale
    scene_geometry = {}
    for key, value in geometry.items():
        if key == 'points':
            scene_geometry[key] = [[x / scale, y / scale] for x, y in (_point(point, 'point') for point in value)]
        elif key == 'angle':
            scene_geometry[key] = _number(value, key)
        else:
            scene_geometry[key] = _number(value, key) / scale
    with app.doc_lock:
        document = app.document
        if not _current(app, model):
            return {'ok': False, 'error': _STALE}
        shape, hint = roi_target(document.spec, document.current_node, model, view.mode)
        if shape is None or shape.name != name or shape.kind != kind:
            return {'ok': False, 'error': hint or f'{name!r} is not the editable object of the canvas.'}
        try:
            commit_roi(document, model, name, kind, scene_geometry, (px / scale, py / scale), bool(body.get('free')))
        except ValueError as exc:
            app.broadcast('notice', {'text': str(exc)})
            return {'ok': False, 'error': str(exc)}
    return {'ok': True}


# ---- Del ----
def _post_delete(app, _req):
    """Edit > Delete node from the canvas (gui.model_tree.delete_current): one undoable edit, or the refusal text."""
    with app.doc_lock:
        operation, label = delete_target(app.document)
        if operation is not None:
            try:
                operation()
            except (ValueError, KeyError) as exc:   # the document's user errors (gui.helpers.run_user_operation)
                label = f'{label}: {error_message(exc)}'
            else:
                return {'ok': True}
    app.broadcast('notice', {'text': label})
    return {'ok': False, 'error': label}
