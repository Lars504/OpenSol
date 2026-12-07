"""Canvas edits of existing geometry in the browser (move, rotate, scale, mirror, duplicate, clipboard, arrays,
booleans, align); every rule is app_state.canvas_transform's, static/edit_tools.js holds the palette, menus, keys and
drag previews.

Routes (registered by scene_api; both take scene_api's view query, so the edit uses the shown layer / view):
  GET  /api/scene/edit_info   ?px=&py= [m per CSS pixel, optional]: canvas_transform.edit_menu for the selection
                              plus {revision, available (geometry view of a valid model), pick: [[[x, y], ...]]
                              (outlines of the selection's primitives [m] for drag previews; its box when they hold
                              over PICK_MAX_POINTS points), scale, unit}
  POST /api/scene/edit        {op, values {field: value [m | deg | count]} (+ drag, direction, large, steps), px, py,
                              clipboard?}: one undoable edit (canvas_transform.run_edit) -> {ok, note, clipboard?} |
                              {ok: false, error} (a refusal: also broadcast as a notice; an edit after the document
                              moved on is refused, the client reloads)."""
import math

from ..app_state.canvas_transform import TransformRefused, edit_menu, run_edit
from ..model.geometry import primitive_names
from . import scene_api

PICK_MAX_POINTS = 20_000   # outline points sent for drag previews; above: the selection's bounding box
_STALE = 'The model changed while editing: try again.'
_NOT_HERE = 'Edit geometry in the geometry view of a valid model.'


def register(app):
    app.route('GET', '/api/scene/edit_info', _get_edit_info, exact=True)
    app.route('POST', '/api/scene/edit', _post_edit, exact=True)


def _pixel(px, py):
    """Metres per CSS pixel (the finer axis), None when not given."""
    if px is None or py is None:
        return None
    if not (math.isfinite(px) and math.isfinite(py) and px > 0.0 and py > 0.0):
        raise ValueError(f'px / py (metres per pixel) must be > 0, got {px!r}, {py!r}')
    return min(px, py)


def _pick(model, tops, box) -> list:
    """Outline polylines [m] of the selection's primitives (array copies included), or its box when too many."""
    polylines, count = [], 0
    for top in tops:
        if top not in model.shapes:
            continue
        for name in primitive_names(top, model.shapes):
            for polyline in model.outlines.get(name, ()):
                count += len(polyline)
                if count > PICK_MAX_POINTS:
                    return [] if box is None else [[[box[0], box[1]], [box[2], box[1]], [box[2], box[3]],
                                                    [box[0], box[3]], [box[0], box[1]]]]
                polylines.append([[float(x), float(y)] for x, y in polyline])
    return polylines


def _get_edit_info(app, req):
    pixel = _pixel(scene_api._float_query(req, 'px', False), scene_api._float_query(req, 'py', False))
    shown = scene_api._shown(app, scene_api._view_query(req))
    model, view = shown.model, shown.view
    if model.size_x is None or view.mode != 'geometry':
        return {'available': False, 'reason': _NOT_HERE, 'revision': model.revision, 'tops': []}
    with app.doc_lock:
        if model.revision != app.document.revision:
            return {'available': False, 'reason': _STALE, 'revision': model.revision, 'tops': [], 'stale': True}
        info = edit_menu(app.document, model, pixel)
    info.update(available=True, revision=model.revision, scale=model.scale, unit=model.unit, view=model.view,
                pick=_pick(model, info['tops'], info['box']))
    return info


def _post_edit(app, req):
    body = req.json
    if not isinstance(body, dict) or not isinstance(body.get('op'), str):
        raise ValueError('edit needs a JSON body {op, values, px, py}')
    values = body.get('values') or {}
    if not isinstance(values, dict):
        raise ValueError('values must be an object')
    pixel = _pixel(body.get('px'), body.get('py'))
    shown = scene_api._shown(app, scene_api._view_query(req))
    model, view = shown.model, shown.view
    if model.size_x is None or view.mode != 'geometry':
        return {'ok': False, 'error': _NOT_HERE}
    with app.doc_lock:
        if model.revision != app.document.revision:
            return {'ok': False, 'error': _STALE}
        try:
            reply = run_edit(app.document, model, body['op'], values, pixel, body.get('clipboard'))
        except TransformRefused as exc:
            app.broadcast('notice', {'text': str(exc)})
            return {'ok': False, 'error': str(exc)}
    return {'ok': True, **reply}
