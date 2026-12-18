"""Model canvas shape tools of the browser (app_state.canvas_draw_shapes over HTTP): previews, typed points, snap
candidates and the add of the CAD-style draw tools; static/draw_tools.js keeps their state machine.

Routes (registered by scene_api; each takes scene_api's view query, so it acts on the shown layer / view):
  GET  /api/scene/snap_points  -> {points: (n, 2) float64 [m] array, kinds: (n,) uint8 array (SNAP_* codes),
                               revision} of the shown top view ({points: null} outside it)
  POST /api/scene/shape_preview {tool, points [[x, y] m], exact [bool], via [bool] (arc through points), options
                               {key: m | deg | count}, px, py [m per CSS pixel], free (Shift), closing} ->
                               {polylines [[[x, y]]] [m], valid, message, values {field: m | deg}}
  POST /api/scene/shape_point  {tool, points, values {field: m | deg}, cursor [x, y] | null} -> {point [x, y] [m]}
                               (a typed point: canvas_draw_shapes.typed_point)
  POST /api/scene/shape_draw   {tool, points, exact, via, options, px, py, free} -> {ok, names} | {ok: false, error}
                               (one undoable edit; refused when the model moved on; Select domain reframes the
                               region instead, names [], its note broadcast as a notice)
GET /api/scene/tools (scene_edit) carries the shape tools through `with_shape_tools`."""
import math

from ..app_state.canvas_draw_shapes import (SHAPE_TOOLS, add_drawing, drawing, snap_points, snap_settings,
                                            tool_entry, tools_for, typed_point)
from ..app_state.canvas_texts import DRAW_NEEDS_GEOMETRY_TEXT, SIDE_VIEW_EDIT_HINT
from ..app_state.canvas_model import MODES
from . import scene_api

_STALE = 'The model changed while drawing: try again.'
_MAX_POINTS = 10000   # points of one request (a long polygon is far below)


def register(app):
    app.route('GET', '/api/scene/snap_points', _get_snap_points, exact=True)
    app.route('POST', '/api/scene/shape_preview', _post_preview, exact=True)
    app.route('POST', '/api/scene/shape_point', _post_point, exact=True)
    app.route('POST', '/api/scene/shape_draw', _post_draw, exact=True)
    if 'draw_tools.js' not in app.static_scripts:
        app.static_scripts.append('draw_tools.js')


def with_shape_tools(entries, dimensions) -> dict:
    """{tools, snap} of GET /api/scene/tools: the canvas tool entries with the shape tool fields merged into the ones
    of the same name, the other shape tools of the model's dimension after the last geometry tool."""
    offered = {tool.name: tool for tool in tools_for(dimensions)}
    merged, extra = [], [name for name in offered if name not in {entry['name'] for entry in entries}]
    last_geometry = max((index for index, entry in enumerate(entries) if entry['view'] == 'geometry'), default=-1)
    for index, entry in enumerate(entries):
        if entry['name'] in offered:
            entry = {**entry, 'label': offered[entry['name']].label, **tool_entry(offered[entry['name']])}
        merged.append(entry)
        if index == last_geometry:
            merged.extend({'name': name, 'label': offered[name].label, 'view': 'geometry',
                           'refusal': {mode: '' if mode == 'geometry' else DRAW_NEEDS_GEOMETRY_TEXT for mode in MODES},
                           **tool_entry(offered[name])} for name in extra)
    return {'tools': merged, 'snap': snap_settings()}


# ---- request values ----
def _body(req):
    if not isinstance(req.json, dict):
        raise ValueError('expected a JSON object body')
    return req.json


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number, got {value!r}')
    return float(value)


def _points(value, name='points'):
    if not isinstance(value, list) or len(value) > _MAX_POINTS:
        raise ValueError(f'{name} must be a list of at most {_MAX_POINTS} [x, y] pairs')
    points = []
    for point in value:
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f'{name} entries must be [x, y], got {point!r}')
        points.append((_number(point[0], f'{name} x'), _number(point[1], f'{name} y')))
    return points


def _flags(value, count, name):
    if value is None:
        return [False] * count
    if not isinstance(value, list) or len(value) != count or not all(isinstance(flag, bool) for flag in value):
        raise ValueError(f'{name} must be a list of {count} booleans')
    return value


def _numbers(value, name):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f'{name} must be an object {{key: number}}')
    return {str(key): _number(number, f'{name}.{key}') for key, number in value.items() if number is not None}


def _tool(body):
    tool = body.get('tool')
    if tool not in SHAPE_TOOLS:
        raise ValueError(f'tool must be one of {", ".join(SHAPE_TOOLS)}, got {tool!r}')
    return tool


def _pixel(body, model):
    """One screen pixel in scene units (the smaller axis', as canvas_edit)."""
    px, py = _number(body.get('px'), 'px'), _number(body.get('py'), 'py')
    if not (px > 0.0 and py > 0.0):
        raise ValueError(f'px / py (metres per pixel) must be > 0, got {px:g}, {py:g}')
    return min(px, py) / model.scale


def _drawn(app, req):
    """(model, refusal) of the view the request draws in: the Top view of the geometry view, else a hint."""
    shown = scene_api._shown(app, scene_api._view_query(req))
    model = shown.model
    if model.size_x is None:
        return model, 'The model has no valid domain to draw in.'
    if shown.view.mode != 'geometry':
        return model, DRAW_NEEDS_GEOMETRY_TEXT
    if model.view != 'xy':
        return model, SIDE_VIEW_EDIT_HINT
    return model, ''


def _drawing(model, body, tool, closing):
    points = _points(body.get('points'))
    return drawing(model, tool, points, _flags(body.get('exact'), len(points), 'exact'),
                   _flags(body.get('via'), len(points), 'via'), _numbers(body.get('options'), 'options'),
                   _pixel(body, model), bool(body.get('free')), closing)


# ---- routes ----
def _get_snap_points(app, req):
    model, refusal = _drawn(app, req)
    if refusal:
        return {'points': None, 'kinds': None, 'revision': model.revision}
    points, kinds = snap_points(model)
    # arrays go out as stored {'$array'} refs (the JSON encoder takes no ndarray); draw_tools.js fetches the bytes
    return {'points': scene_api._array_ref(app, points), 'kinds': scene_api._array_ref(app, kinds),
            'revision': model.revision}


def _post_preview(app, req):
    body = _body(req)
    tool = _tool(body)
    model, refusal = _drawn(app, req)
    if refusal:
        return {'polylines': [], 'valid': False, 'message': refusal, 'values': {}}
    try:
        shape = _drawing(model, body, tool, bool(body.get('closing')))
    except ValueError as exc:   # a typed option out of range: shown under the canvas, not an error banner
        return {'polylines': [], 'valid': False, 'message': str(exc), 'values': {}}
    return {'polylines': shape.preview, 'valid': shape.valid, 'message': shape.message, 'values': shape.values}


def _post_point(app, req):
    body = _body(req)
    tool = _tool(body)
    cursor = body.get('cursor')
    cursor = None if cursor is None else _points([cursor], 'cursor')[0]
    x, y = typed_point(tool, _points(body.get('points')), _numbers(body.get('values'), 'values'), cursor)
    return {'point': [x, y]}


def _post_draw(app, req):
    body = _body(req)
    tool = _tool(body)
    model, refusal = _drawn(app, req)
    if refusal:
        return {'ok': False, 'error': refusal}
    try:
        shape = _drawing(model, body, tool, True)
    except ValueError as exc:
        return {'ok': False, 'error': str(exc)}
    if not shape.valid:
        return {'ok': False, 'error': shape.message}
    with app.doc_lock:
        if model.revision != app.document.revision:
            return {'ok': False, 'error': _STALE}
        try:
            names, note = add_drawing(app.document, model, tool, shape.objects)
        except ValueError as exc:
            app.broadcast('notice', {'text': str(exc)})
            return {'ok': False, 'error': str(exc)}
    if note:   # Select domain: what moved
        app.broadcast('notice', {'text': note})
    return {'ok': True, 'names': names}
