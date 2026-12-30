"""Model-canvas editing rules both GUIs share (Qt `gui.canvas_interaction`, browser `web.scene_api` + canvas.js): the
canvas tools and Add object kinds, the editable ROI of the current object (target, handles, read-back with the
half-pixel keep and `to_si` rounding, cell-centre nudge, expression lock), the draw tools' shapes (rubber band
preview, line snap, polygon close, layer heights), the click on the select tool and the line profile's default line.

Coordinates: `scene` values are in scene units (metres / model.scale, the Qt canvas' plot units); `pixel` is the
length of one screen pixel in scene units (Qt: `viewPixelSize()`; the browser sends metres per CSS pixel, divided by
the scale). numpy only; `model` is a canvas_model.EvaluatedModel."""
import math
from functools import partial

import numpy as np

from ..model.expressions import ExpressionError, error_message
from ..model.geometry import GEOMETRY_KINDS, PRISM_KINDS, polygon_corners
from .canvas_scene import hit_entity, hit_object, node_feature_type
from .canvas_texts import DRAW_NEEDS_GEOMETRY_TEXT, PROFILE_NEEDS_FIELD_VIEW_TEXT, SIDE_VIEW_EDIT_HINT
from .document import ESTIMATION_NODE
from .tree import set_estimation

# (tool, label) of the canvas tools in menu order (Geometry menu: all but 'profile'; the Line profile tool lives in the
# Study menu / Results Line profile tab); TOOLBAR_TOOLS: the toolbar subset
CANVAS_TOOLS = (('select', 'Select'), ('rectangle', 'Draw rectangle'), ('circle', 'Draw circle'),
                ('ellipse', 'Draw ellipse'), ('polygon', 'Draw polygon'), ('point', 'Add point'),
                ('line', 'Draw line'), ('profile', 'Line profile'))
TOOLS = tuple(tool for tool, _label in CANVAS_TOOLS)
TOOLBAR_TOOLS = ('select', 'rectangle', 'circle', 'polygon', 'line', 'point')
DRAG_TOOLS = frozenset({'rectangle', 'circle', 'ellipse', 'line'})     # rubber-band tools
DRAW_TOOLS = DRAG_TOOLS | {'polygon', 'point'}                           # tools that add objects (geometry view only)


def tool_view(tool):
    """The only canvas view `tool` works in and is offered in (toolbar, menus): 'geometry' for the draw tools, 'field'
    for the line profile, None for Select (every view)."""
    if tool not in TOOLS:
        raise ValueError(f'unknown canvas tool {tool!r}; valid: {", ".join(TOOLS)}')
    return 'geometry' if tool in DRAW_TOOLS else 'field' if tool == 'profile' else None


def tool_refusal(tool, mode):
    """Hint of a tool asked for outside its view (shown in the canvas banner), '' when `mode` allows it."""
    wanted = tool_view(tool)
    if wanted is None or wanted == mode:
        return ''
    return DRAW_NEEDS_GEOMETRY_TEXT if wanted == 'geometry' else PROFILE_NEEDS_FIELD_VIEW_TEXT

# Params that place an editable object; an expression in any of them locks the ROI
POSITION_PARAMS = {'rectangle': ('x0', 'y0', 'x1', 'y1'), 'circle': ('cx', 'cy', 'r'),
                   'ellipse': ('cx', 'cy', 'a', 'b', 'angle'), 'polygon': ('points',), 'point': ('x', 'y'),
                   'line': ('x0', 'y0', 'x1', 'y1')}
DRAGGABLE_KINDS = frozenset(POSITION_PARAMS)   # geometry kinds the canvas can move (settings panel drag hint)

ROI_COLOR = '#e6550d'
DRAW_COLOR = '#0050c8'
PROFILE_COLOR = '#c000c0'
MIN_DRAG_PX = 3               # shorter rubber-band drags are ignored
SNAP_TAN = math.tan(math.radians(10.0))   # lines within 10 deg of an axis snap to it (Shift = free)
SCENE_DECIMALS = 3            # edited / drawn coordinates round to 1e-3 scene units, finer when a pixel is smaller
ELLIPSE_SEGMENTS = 96         # rubber-band circles / ellipses
PROFILE_MARGIN = 0.1          # default profile line: this fraction of the field width in from each side
EDIT_ERRORS = (ValueError, KeyError, ExpressionError)   # a refused canvas edit (ExpressionError is a ValueError)


# ---- tools and Add object ----
def add_object_kinds(spec) -> list:
    """GeometryKinds of Geometry > Add object for the model's dimension (box / cylinder_z / sphere only in 3D), plain
    shapes first, then the composite ones (a separator between, as the model tree's Add menu)."""
    model_dimensions = 3 if spec.is_3d else 2
    kinds = [kind for kind in GEOMETRY_KINDS.values() if model_dimensions in kind.dimensions]
    return [kind for kind in kinds if not kind.composite] + [kind for kind in kinds if kind.composite]


# ---- coordinates ----
def uses_expressions(params, kind) -> bool:
    """True when a position param of the object is an expression (text) and the ROI must stay locked."""
    for name in POSITION_PARAMS[kind]:
        value = params.get(name)
        if isinstance(value, str):
            return True
        if name == 'points' and isinstance(value, (list, tuple)):
            if any(isinstance(coordinate, str) for point in value if isinstance(point, (list, tuple))
                   for coordinate in point):
                return True
    return False


def snap_segment(anchor, moving):
    """`moving` snapped so anchor -> moving is horizontal / vertical when within 10 degrees of it."""
    delta_x, delta_y = moving[0] - anchor[0], moving[1] - anchor[1]
    if abs(delta_y) <= SNAP_TAN * abs(delta_x):
        return moving[0], anchor[1]
    if abs(delta_x) <= SNAP_TAN * abs(delta_y):
        return anchor[0], moving[1]
    return moving


def ellipse_polyline(cx, cy, semi_x, semi_y, n_segments=ELLIPSE_SEGMENTS):
    theta = np.linspace(0.0, 2.0 * np.pi, n_segments + 1)
    return np.column_stack([cx + semi_x * np.cos(theta), cy + semi_y * np.sin(theta)])


def on_cell_centre(model, value, axis, step) -> bool:
    """True when `value` [m] lies within 1e-3 `step` of a cell centre along axis 'x' / 'y' / 'z' of a uniform mesh."""
    if model.cells is None or not model.mesh.uniform:
        return False
    centres = model.cells.centers(axis)
    if centres is None:   # z of a 2D mesh
        return False
    index = int(np.searchsorted(centres, value))
    nearest = centres[max(0, index - 1):index + 1]
    return nearest.size > 0 and float(np.min(np.abs(nearest - value))) <= 1e-3 * step


def to_si(model, scene_value, pixel, axis=None) -> float:
    """Scene coordinate -> metres with a clean decimal representation, rounded to the finer of 1e-3 scene units and
    one significant digit of the screen pixel size `pixel` (scene units; the smaller of both axes'), so zooming in
    allows finer shapes. With axis 'x' / 'y' / 'z' (a rectangle / polygon / prism edge) a value on a uniform mesh's
    cell centre moves up one rounding step: no float32 tie."""
    decimals = SCENE_DECIMALS
    if math.isfinite(pixel) and pixel > 0:
        decimals = max(decimals, -math.floor(math.log10(pixel)))
    exponent = int(round(math.log10(model.scale)))
    rounded = round(float(scene_value), decimals)
    value = float(f'{rounded:.{decimals}f}e{exponent}') + 0.0
    if axis is not None and on_cell_centre(model, value, axis, 10.0 ** (exponent - decimals)):
        value = float(f'{rounded + 10.0 ** -decimals:.{decimals}f}e{exponent}') + 0.0
    return value


# ---- editable ROI ----
def roi_target(spec, node, model, mode):
    """(shape or None, hint) of the editable ROI: the current ('geometry', name) node's object outside the field view,
    in the top view, positioned by numbers and drawn in the xy plane; the hint says why an object of the node has
    none ('' otherwise)."""
    if mode == 'field' or not node or node[0] != 'geometry' or len(node) != 2:
        return None, ''
    shape = model.shapes.get(node[1])
    if shape is None:
        return None, ''
    if model.view != 'xy':
        return None, SIDE_VIEW_EDIT_HINT
    if shape.kind not in POSITION_PARAMS:
        return None, ''
    try:
        params = spec.geometry_object(shape.name).params
    except KeyError:
        return None, ''
    if not isinstance(params, dict):
        return None, ''
    if uses_expressions(params, shape.kind):
        return None, f"'{shape.name}' is positioned by expressions: edit it in the settings panel."
    if shape.values.get('axis', 'z') != 'z':   # its x, y are not the drawn plane's
        return None, f"'{shape.name}' is extruded along {shape.values['axis']}: edit it in the settings panel."
    return shape, ''


def roi_geometry(shape, scale) -> dict:
    """ROI handles of a shape in units of `scale` metres (Qt: model.scale; the browser: 1.0 = metres): rectangle
    {x0, y0, x1, y1}, circle {cx, cy, r}, ellipse {cx, cy, a, b, angle [deg]}, polygon {points}, line {x0, y0, x1,
    y1}, point {x, y}."""
    values = shape.values
    inverse = 1.0 / scale
    if shape.kind == 'polygon':
        return {'points': [[float(x) * inverse, float(y) * inverse] for x, y in polygon_corners(values)]}
    geometry = {name: float(values[name]) * inverse for name in POSITION_PARAMS[shape.kind] if name != 'angle'}
    if shape.kind == 'ellipse':
        geometry['angle'] = float(values['angle'])
    return geometry


def roi_params(model, name, kind, geometry, pixel_size, free=False) -> dict:
    """Spec params [m] of an ROI read back as `geometry` (roi_geometry's keys, scene units; a rectangle's corners in
    any order): a param within half a pixel of its stored value keeps it, a moved one is rounded by to_si (a drag never
    re-rounds what it did not move); a line's dragged end snaps to horizontal / vertical unless `free`. pixel_size:
    (width, height) of a screen pixel in scene units. ValueError on a degenerate shape."""
    scale = model.scale
    previous = model.shapes.get(name)
    stored = dict(previous.values) if previous is not None else {}
    half_pixel = 0.5 * max(pixel_size)
    pixel = min(pixel_size)

    def si(scene_value, stored_si=None, axis=None):
        if stored_si is not None and abs(scene_value - stored_si / scale) <= half_pixel:
            return float(stored_si)
        return to_si(model, scene_value, pixel, axis)

    if kind == 'rectangle':
        x0, x1 = sorted((float(geometry['x0']), float(geometry['x1'])))
        y0, y1 = sorted((float(geometry['y0']), float(geometry['y1'])))
        if previous is not None:
            stored['x0'], stored['x1'] = sorted((stored['x0'], stored['x1']))
            stored['y0'], stored['y1'] = sorted((stored['y0'], stored['y1']))
        params = {'x0': si(x0, stored.get('x0'), 'x'), 'y0': si(y0, stored.get('y0'), 'y'),
                  'x1': si(x1, stored.get('x1'), 'x'), 'y1': si(y1, stored.get('y1'), 'y')}
        if params['x0'] == params['x1'] or params['y0'] == params['y1']:
            raise ValueError('rectangle has zero width or height')
        return params
    if kind in ('circle', 'ellipse'):
        center_params = {'cx': si(float(geometry['cx']), stored.get('cx')),
                         'cy': si(float(geometry['cy']), stored.get('cy'))}
        if kind == 'circle':
            params = {**center_params, 'r': si(abs(float(geometry['r'])), stored.get('r'))}
            if not params['r'] > 0:
                raise ValueError('circle radius is zero')
            return params
        angle = (float(geometry['angle']) + 180.0) % 360.0 - 180.0
        stored_angle = stored.get('angle')
        if stored_angle is not None and abs(angle - ((stored_angle + 180.0) % 360.0 - 180.0)) <= 1e-9:
            angle_param = float(stored_angle)
        else:
            angle_param = round(angle, SCENE_DECIMALS) + 0.0
        params = {**center_params, 'a': si(abs(float(geometry['a'])), stored.get('a')),
                  'b': si(abs(float(geometry['b'])), stored.get('b')), 'angle': angle_param}
        if not (params['a'] > 0 and params['b'] > 0):
            raise ValueError('ellipse semi-axis is zero')
        return params
    if kind == 'polygon':
        vertices = [(float(x), float(y)) for x, y in geometry['points']]
        if len(vertices) < 3:
            raise ValueError('polygon needs at least 3 vertices')
        stored_points = polygon_corners(stored) if stored else []
        if len(stored_points) == len(vertices):   # same vertices: per coordinate
            return {'points': [[si(vertex_x, x, 'x'), si(vertex_y, y, 'y')]
                               for (vertex_x, vertex_y), (x, y) in zip(vertices, stored_points)]}
        points = []   # a vertex was added / removed: keep whole stored vertices that did not move
        for vertex_x, vertex_y in vertices:
            kept = next(([float(x), float(y)] for x, y in stored_points
                         if abs(vertex_x - x / scale) <= half_pixel and abs(vertex_y - y / scale) <= half_pixel),
                        None)
            points.append(kept if kept is not None
                          else [to_si(model, vertex_x, pixel, 'x'), to_si(model, vertex_y, pixel, 'y')])
        return {'points': points}
    if kind == 'line':
        start = (float(geometry['x0']), float(geometry['y0']))
        end = (float(geometry['x1']), float(geometry['y1']))
        if not free and previous is not None:
            old_start = (stored['x0'] / scale, stored['y0'] / scale)
            old_end = (stored['x1'] / scale, stored['y1'] / scale)
            # the endpoint that moved less is the anchor; the dragged one snaps
            if math.dist(start, old_start) <= math.dist(end, old_end):
                end = snap_segment(start, end)
            else:
                start = snap_segment(end, start)
        params = {'x0': si(start[0], stored.get('x0')), 'y0': si(start[1], stored.get('y0')),
                  'x1': si(end[0], stored.get('x1')), 'y1': si(end[1], stored.get('y1'))}
        if (params['x0'], params['y0']) == (params['x1'], params['y1']):
            raise ValueError('line has zero length')
        return params
    if kind == 'point':
        return {'x': si(float(geometry['x']), stored.get('x')), 'y': si(float(geometry['y']), stored.get('y'))}
    raise ValueError(f'no canvas ROI for {kind!r} objects')


def commit_roi(document, model, name, kind, geometry, pixel_size, free=False, origin=None):
    """One document.mutate('geometry') with the ROI's read-back params (roi_params). Raises EDIT_ERRORS with the
    message the canvas reports ('Edit <name>: ...')."""
    try:
        params = roi_params(model, name, kind, geometry, pixel_size, free)

        def apply(spec):
            spec.geometry_object(name).params.update(params)

        document.mutate('geometry', apply, label=f'Edit {name}', origin=origin)
    except EDIT_ERRORS as exc:
        raise ValueError(f'Edit {name}: {error_message(exc)}') from None


# ---- draw tools ----
def drawn_shape(model, kind, start, end, free, pixel):
    """(params [m] or None when degenerate, (N, 2) scene preview) of a rubber-band drag start -> end (scene units)
    of the rectangle / circle / ellipse / line tool; `free` (Shift) leaves a line unsnapped."""
    def si(value, axis=None):
        return to_si(model, value, pixel, axis)

    start, end = (float(start[0]), float(start[1])), (float(end[0]), float(end[1]))
    if kind == 'rectangle':
        x0, x1 = sorted((start[0], end[0]))
        y0, y1 = sorted((start[1], end[1]))
        params = {'x0': si(x0, 'x'), 'y0': si(y0, 'y'), 'x1': si(x1, 'x'), 'y1': si(y1, 'y')}
        preview = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
        valid = params['x0'] != params['x1'] and params['y0'] != params['y1']
    elif kind == 'circle':
        radius = math.dist(start, end)
        params = {'cx': si(start[0]), 'cy': si(start[1]), 'r': si(radius)}
        preview = ellipse_polyline(start[0], start[1], radius, radius)
        valid = params['r'] > 0
    elif kind == 'ellipse':
        center = (0.5 * (start[0] + end[0]), 0.5 * (start[1] + end[1]))
        semi_a, semi_b = 0.5 * abs(end[0] - start[0]), 0.5 * abs(end[1] - start[1])
        params = {'cx': si(center[0]), 'cy': si(center[1]), 'a': si(semi_a), 'b': si(semi_b), 'angle': 0.0}
        preview = ellipse_polyline(center[0], center[1], semi_a, semi_b)
        valid = params['a'] > 0 and params['b'] > 0
    elif kind == 'line':
        end = end if free else snap_segment(start, end)
        params = {'x0': si(start[0]), 'y0': si(start[1]), 'x1': si(end[0]), 'y1': si(end[1])}
        preview = np.array([start, end])
        valid = (params['x0'], params['y0']) != (params['x1'], params['y1'])
    else:
        raise ValueError(f'{kind!r} is not a rubber-band tool; valid: {", ".join(sorted(DRAG_TOOLS))}')
    return (params if valid else None), preview


def point_params(model, position, pixel) -> dict:
    """Add point tool: params [m] of a click at `position` (scene units)."""
    return {'x': to_si(model, position[0], pixel), 'y': to_si(model, position[1], pixel)}


def polygon_params(model, vertices, pixel):
    """(params or None, message) of the polygon tool's clicked vertices (scene units) on close: rounded by to_si,
    repeated vertices (a double click) and a closing copy of the first one dropped; None + why with fewer than 3."""
    points = []
    for x, y in vertices:
        point = [to_si(model, x, pixel, 'x'), to_si(model, y, pixel, 'y')]
        if not points or point != points[-1]:
            points.append(point)
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    if len(points) < 3:
        return None, 'A polygon needs at least 3 distinct vertices.'
    return {'points': points}, ''


def layer_params(model, kind, params) -> dict:
    """3D: a drawn object gets the shown layer's heights (exact bounds: rounding would split the layer); 2D or all
    layers: unchanged."""
    layer = model.layer
    if layer is None:
        return params
    if kind in PRISM_KINDS:
        return {**params, 'z0': layer[0], 'z1': layer[1]}
    if kind in ('point', 'line'):
        return {**params, 'z': model.layer_z}
    return params


def add_drawn_object(document, model, kind, params) -> str:
    """document.add_geometry of a drawn object in the shown layer (layer_params); returns its name. Raises ValueError
    with the message the canvas reports ('Add <kind label>: ...')."""
    try:
        return document.add_geometry(kind, layer_params(model, kind, params))
    except EDIT_ERRORS as exc:
        kind_text = GEOMETRY_KINDS[kind].label.lower() if kind in GEOMETRY_KINDS else kind
        raise ValueError(f'Add {kind_text}: {error_message(exc)}') from None


# ---- select tool ----
def select_at(document, model, x, y, pixel, control=False, shift=False):
    """A select-tool click at scene point (x, y) [m] (pixel: metres per screen pixel, the larger axis'). With a
    selecting node current: toggle the eligible entity hit (Ctrl: only 'all'; Ctrl elsewhere selects the object
    instead, a miss only explains; a material without a selection takes 'all' by a plain click between shapes).
    Without one: select the object under (x, y); Shift adds it to / removes it from the selected objects. Returns the canvas hint: None = keep the shown one, '' = clear it, else its text. A refused
    toggle raises ValueError ('Toggle <entity>: ...')."""
    node = document.current_node
    try:
        wanted_kind = document.selection_kind(node) if node else None
    except (KeyError, ValueError):
        wanted_kind = None
    if wanted_kind is not None:
        entity = hit_entity(model, x, y, wanted_kind, node_feature_type(document, node), pixel)
        if entity == 'all' and node[0] == 'material' and not control:   # a gap between shapes: no object to select
            if document.selection_of(node):
                return (f"No shape here, only the gap between shapes. Ctrl+click switches 'Whole domain' of "
                        f'{node[1]} on or off; materials on shapes stay on top.')
            document.toggle_selection_entity(node, 'all')
            return (f'{node[1]} now fills the whole domain, under the materials on shapes: so it fills the gaps '
                    'between them. Ctrl+click here takes it back.')
        if entity is not None and (entity == 'all') == control:
            try:
                document.toggle_selection_entity(node, entity)
            except EDIT_ERRORS as exc:
                raise ValueError(f'Toggle {entity}: {error_message(exc)}') from None
            return None
        if not control:
            return ("Ctrl+click on empty space toggles 'all' (the whole domain)." if entity == 'all' else
                    f'No eligible {wanted_kind} here; Ctrl+click selects the object.')
    name = hit_object(model, x, y, pixel)
    if name is None:
        return None
    if shift and wanted_kind is None:   # on_canvas: the canvas keeps its view (canvas_model.selection_view)
        document.toggle_geometry_group(name, on_canvas=True)
    else:
        document.select(('geometry', name), on_canvas=True)
    return ''   # drop a stale miss hint


# ---- Edit > Delete node ----
def delete_target(document):
    """What Edit > Delete node removes with the model tree or the canvas focused (both GUIs): (operation, label) with
    `operation()` the one undoable edit (the selected objects of a multi-selection, the current named node; the
    parameter estimation node switches estimation off) and `label` the prefix of its refusal, or (None, message) when
    nothing can be deleted (the message for the status bar)."""
    group = list(document.geometry_group)
    if group:
        return partial(document.delete_geometry, group), f'Delete {", ".join(group)}'
    path = tuple(document.current_node or ())
    if path == ESTIMATION_NODE:
        return partial(set_estimation, document, False), 'Parameter estimation'
    if len(path) < 2:
        return None, 'Select a named model node to delete'
    if path[0] == 'derived_plot':   # not a spec item: its curves are deleted one by one
        return None, f"Plot '{path[1]}' is deleted with its last derived curve: delete the curves"
    return partial(document.delete_node, path), f'Delete {path[-1]}'


# ---- line profile ----
def default_profile_line(extent):
    """((x0, y), (x1, y)) [m] of the line profile tool's first line over a field extent (x0, x1, y0, y1) [m]: across
    the middle, PROFILE_MARGIN of the width in from each side."""
    x0, x1, y0, y1 = (float(value) for value in extent)
    y_middle, margin = 0.5 * (y0 + y1), PROFILE_MARGIN * (x1 - x0)
    return (x0 + margin, y_middle), (x1 - margin, y_middle)
