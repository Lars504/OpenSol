"""Canvas editing interaction (a ModelCanvas mixin): the editable ROI of the current object, clicks and hit tests,
the draw tools (rubber band, polygon) and the line profile ROI (GUI thread)."""
import math

import numpy as np
from PySide6 import QtCore, QtWidgets
import pyqtgraph as pg

from ..model.expressions import ExpressionError, error_message
from ..model.geometry import GEOMETRY_KINDS, PRISM_KINDS
from ..viz.common import line_profile
from .canvas_common import _POSITION_PARAMS, _PassiveScatter, _SIDE_VIEW_EDIT_HINT

_ROI_COLOR = '#e6550d'
_DRAW_COLOR = '#0050c8'
_PROFILE_COLOR = '#c000c0'
_HIT_TOLERANCE_PX = 6          # click distance to a face / outline (boundary selections, outline picking)
_NEAREST_TOLERANCE_PX = 12     # click distance to a point / line object
_MIN_DRAG_PX = 3               # shorter rubber-band drags are ignored
_SNAP_TAN = math.tan(math.radians(10.0))   # lines within 10 deg of an axis snap to it (Shift = free)
_SCENE_DECIMALS = 3            # edited / drawn coordinates round to 1e-3 scene units, finer when a pixel is smaller
_NATIVE_PROFILE_SAMPLES = 20_000   # drawn line profiles (exact field cells): at most this many samples


def _polyline_distance(x, y, polyline):
    """Shortest distance from (x, y) to an (N, 2) polyline (a single vertex is a point)."""
    if len(polyline) == 1:
        return math.hypot(x - polyline[0, 0], y - polyline[0, 1])
    starts, ends = polyline[:-1], polyline[1:]
    segment = ends - starts
    offset = np.array([x, y]) - starts
    length_squared = np.maximum(np.einsum('ij,ij->i', segment, segment), 1e-300)
    fraction = np.clip(np.einsum('ij,ij->i', offset, segment) / length_squared, 0.0, 1.0)
    closest = starts + fraction[:, None] * segment
    return float(np.min(np.hypot(closest[:, 0] - x, closest[:, 1] - y)))


def _uses_expressions(params, kind):
    """True when a position param of the object is an expression (text) and the ROI must stay locked."""
    for name in _POSITION_PARAMS[kind]:
        value = params.get(name)
        if isinstance(value, str):
            return True
        if name == 'points' and isinstance(value, (list, tuple)):
            if any(isinstance(coordinate, str) for point in value if isinstance(point, (list, tuple))
                   for coordinate in point):
                return True
    return False


def _snap_segment(anchor, moving):
    """`moving` snapped so anchor -> moving is horizontal / vertical when within 10 degrees of it."""
    delta_x, delta_y = moving[0] - anchor[0], moving[1] - anchor[1]
    if abs(delta_y) <= _SNAP_TAN * abs(delta_x):
        return moving[0], anchor[1]
    if abs(delta_x) <= _SNAP_TAN * abs(delta_y):
        return anchor[0], moving[1]
    return moving


def _ellipse_polyline(cx, cy, semi_x, semi_y, n_segments=96):
    theta = np.linspace(0.0, 2.0 * np.pi, n_segments + 1)
    return np.column_stack([cx + semi_x * np.cos(theta), cy + semi_y * np.sin(theta)])


class InteractionMixin:
    """ModelCanvas part of the ROI and draw-tool interaction (uses the canvas' _document, _model, _plot,
    _view_box, _tool, set_tool, _schedule_refresh, _set_edit_message and _report_refused_edit; _CanvasViewBox routes
    clicks and drags to _handle_click / _handle_drag)."""

    # ---- editable ROI ----
    def _sync_roi(self, model):
        """Editable ROI for the current ('geometry', name) node, recreated from the spec values on every redraw (never
        during a drag: the document changes only on change-finished)."""
        self._roi_hint = ''
        target_shape = None
        node = self._document.current_node
        if self.mode != 'field' and node and node[0] == 'geometry' and len(node) == 2:
            shape = model.shapes.get(node[1])
            if shape is not None and model.view != 'xy':
                self._roi_hint = _SIDE_VIEW_EDIT_HINT
            elif shape is not None and shape.kind in _POSITION_PARAMS:
                try:
                    params = self._document.spec.geometry_object(shape.name).params
                except KeyError:
                    params = None
                if isinstance(params, dict) and _uses_expressions(params, shape.kind):
                    self._roi_hint = f"'{shape.name}' is positioned by expressions: edit it in the settings panel."
                elif shape.values.get('axis', 'z') != 'z':   # its x, y are not the drawn plane's
                    self._roi_hint = (f"'{shape.name}' is extruded along {shape.values['axis']}: edit it in the "
                                      f"settings panel.")
                elif isinstance(params, dict):
                    target_shape = shape
        self._remove_roi()
        if target_shape is not None:
            self._create_roi(target_shape)

    def _create_roi(self, shape):
        inverse_scale = 1.0 / self._model.scale
        values = {name: value * inverse_scale for name, value in shape.values.items()
                  if name not in ('points', 'angle', 'axis', 'sidewall_angle')
                  and value is not None}   # unset 3D z params are None
        pen = pg.mkPen(_ROI_COLOR, width=2)
        kind = shape.kind
        if kind == 'rectangle':
            roi = pg.RectROI((values['x0'], values['y0']), (values['x1'] - values['x0'], values['y1'] - values['y0']),
                             pen=pen)
            roi.addScaleHandle([0.0, 0.0], [1.0, 1.0])
            roi.addScaleHandle([1.0, 0.0], [0.0, 1.0])
            roi.addScaleHandle([0.0, 1.0], [1.0, 0.0])
        elif kind == 'circle':
            radius = values['r']
            roi = pg.CircleROI((values['cx'] - radius, values['cy'] - radius), (2 * radius, 2 * radius), pen=pen)
        elif kind == 'ellipse':
            roi = pg.EllipseROI(self._ellipse_origin(values, shape.values['angle']),
                                (2 * values['a'], 2 * values['b']), angle=shape.values['angle'], pen=pen)
        elif kind == 'polygon':
            roi = pg.PolyLineROI([(x * inverse_scale, y * inverse_scale) for x, y in shape.values['points']],
                                 closed=True, pen=pen)
        elif kind == 'line':
            roi = pg.LineSegmentROI([(values['x0'], values['y0']), (values['x1'], values['y1'])], pen=pen)
        else:
            roi = pg.TargetItem(pos=(values['x'], values['y']), size=16, movable=True, pen=pen)
        if kind == 'point':
            roi.sigPositionChangeFinished.connect(self._commit_roi)
        else:
            roi.sigRegionChangeFinished.connect(self._commit_roi)
        roi.setZValue(20)
        self._plot.addItem(roi, ignoreBounds=True)
        self._roi = roi
        self._roi_target = (shape.name, kind)

    @staticmethod
    def _ellipse_origin(scene_values, angle_degrees):
        """Scene position of an ellipse ROI's local origin: centre - R(angle) (a, b)."""
        angle = math.radians(angle_degrees)
        semi_a, semi_b = scene_values['a'], scene_values['b']
        return (scene_values['cx'] - (semi_a * math.cos(angle) - semi_b * math.sin(angle)),
                scene_values['cy'] - (semi_a * math.sin(angle) + semi_b * math.cos(angle)))

    def _remove_roi(self):
        if self._roi is not None:
            self._roi.blockSignals(True)       # no late change-finished commit from a removed ROI
            self._plot.removeItem(self._roi)
        self._roi = None
        self._roi_target = None

    def _commit_roi(self, *args):
        """One document.mutate('geometry', ...) with the ROI's position (see _roi_params; on change-finished only)."""
        if self._roi is None:
            return
        name, kind = self._roi_target
        try:
            params = self._roi_params(name, kind)
        except ValueError as exc:
            self._report_refused_edit(f'Edit {name}: {error_message(exc)}')
            self._schedule_refresh()
            return

        def apply(spec):
            spec.geometry_object(name).params.update(params)

        try:
            self._document.mutate('geometry', apply, label=f'Edit {name}', origin=self)
        except (ValueError, KeyError, ExpressionError) as exc:
            self._report_refused_edit(f'Edit {name}: {error_message(exc)}')
        self._schedule_refresh()      # snaps the ROI to the stored (rounded) values

    def _roi_params(self, name, kind):
        """Spec params [m] read back from the ROI: a param within half a pixel of its stored value keeps it, a moved one
        is rounded by _to_si (a drag never re-rounds what it did not move). ValueError on a degenerate shape."""
        roi = self._roi
        scale = self._model.scale
        previous = self._model.shapes.get(name)
        stored = dict(previous.values) if previous is not None else {}
        half_pixel = 0.5 * max(self._view_box.viewPixelSize())

        def si(scene_value, stored_si=None, axis=None):
            if stored_si is not None and abs(scene_value - stored_si / scale) <= half_pixel:
                return float(stored_si)
            return self._to_si(scene_value, axis)

        if kind == 'rectangle':
            position, size = roi.pos(), roi.size()
            x0, x1 = sorted((position.x(), position.x() + size.x()))
            y0, y1 = sorted((position.y(), position.y() + size.y()))
            if previous is not None:
                stored['x0'], stored['x1'] = sorted((stored['x0'], stored['x1']))
                stored['y0'], stored['y1'] = sorted((stored['y0'], stored['y1']))
            params = {'x0': si(x0, stored.get('x0'), 'x'), 'y0': si(y0, stored.get('y0'), 'y'),
                      'x1': si(x1, stored.get('x1'), 'x'), 'y1': si(y1, stored.get('y1'), 'y')}
            if params['x0'] == params['x1'] or params['y0'] == params['y1']:
                raise ValueError('rectangle has zero width or height')
            return params
        if kind in ('circle', 'ellipse'):
            size = roi.size()
            center = roi.mapToParent(QtCore.QPointF(0.5 * size.x(), 0.5 * size.y()))
            center_params = {'cx': si(center.x(), stored.get('cx')), 'cy': si(center.y(), stored.get('cy'))}
            if kind == 'circle':
                params = {**center_params, 'r': si(0.5 * abs(size.x()), stored.get('r'))}
                if not params['r'] > 0:
                    raise ValueError('circle radius is zero')
                return params
            angle = (roi.angle() + 180.0) % 360.0 - 180.0
            stored_angle = stored.get('angle')
            if stored_angle is not None and abs(angle - ((stored_angle + 180.0) % 360.0 - 180.0)) <= 1e-9:
                angle_param = float(stored_angle)
            else:
                angle_param = round(angle, _SCENE_DECIMALS) + 0.0
            params = {**center_params, 'a': si(0.5 * abs(size.x()), stored.get('a')),
                      'b': si(0.5 * abs(size.y()), stored.get('b')), 'angle': angle_param}
            if not (params['a'] > 0 and params['b'] > 0):
                raise ValueError('ellipse semi-axis is zero')
            return params
        if kind == 'polygon':
            vertices = [roi.mapToParent(handle.pos()) for handle in roi.getHandles()]
            if len(vertices) < 3:
                raise ValueError('polygon needs at least 3 vertices')
            stored_points = stored.get('points') or []
            if len(stored_points) == len(vertices):   # same vertices: per coordinate
                return {'points': [[si(vertex.x(), x, 'x'), si(vertex.y(), y, 'y')]
                                   for vertex, (x, y) in zip(vertices, stored_points)]}
            points = []   # a vertex was added / removed: keep whole stored vertices that did not move
            for vertex in vertices:
                kept = next(([float(x), float(y)] for x, y in stored_points
                             if abs(vertex.x() - x / scale) <= half_pixel and abs(vertex.y() - y / scale) <= half_pixel),
                            None)
                points.append(kept if kept is not None
                              else [self._to_si(vertex.x(), 'x'), self._to_si(vertex.y(), 'y')])
            return {'points': points}
        if kind == 'line':
            start, end = (roi.mapToParent(handle.pos()) for handle in roi.getHandles()[:2])
            start, end = (start.x(), start.y()), (end.x(), end.y())
            free = bool(QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
            if not free and previous is not None:
                old_start = (stored['x0'] / scale, stored['y0'] / scale)
                old_end = (stored['x1'] / scale, stored['y1'] / scale)
                # the endpoint that moved less is the anchor; the dragged one snaps
                if math.dist(start, old_start) <= math.dist(end, old_end):
                    end = _snap_segment(start, end)
                else:
                    start = _snap_segment(end, start)
            params = {'x0': si(start[0], stored.get('x0')), 'y0': si(start[1], stored.get('y0')),
                      'x1': si(end[0], stored.get('x1')), 'y1': si(end[1], stored.get('y1'))}
            if (params['x0'], params['y0']) == (params['x1'], params['y1']):
                raise ValueError('line has zero length')
            return params
        position = roi.pos()
        return {'x': si(position.x(), stored.get('x')), 'y': si(position.y(), stored.get('y'))}

    def _to_si(self, scene_value, axis=None):
        """Scene coordinate -> metres with a clean decimal representation, rounded to the finer of 1e-3 scene units and
        one significant digit of the screen pixel size (so zooming in allows finer shapes). With axis 'x' / 'y' / 'z'
        (a rectangle / polygon / prism edge) a value on a uniform mesh's cell centre moves up one rounding step: no
        float32 tie."""
        pixel = min(self._view_box.viewPixelSize())
        decimals = _SCENE_DECIMALS
        if math.isfinite(pixel) and pixel > 0:
            decimals = max(decimals, -math.floor(math.log10(pixel)))
        exponent = int(round(math.log10(self._model.scale)))
        rounded = round(float(scene_value), decimals)
        value = float(f'{rounded:.{decimals}f}e{exponent}') + 0.0
        if axis is not None and self._on_cell_centre(value, axis, 10.0 ** (exponent - decimals)):
            value = float(f'{rounded + 10.0 ** -decimals:.{decimals}f}e{exponent}') + 0.0
        return value

    def _on_cell_centre(self, value, axis, step):
        """True when `value` [m] lies within 1e-3 `step` of a cell centre along axis 'x' / 'y' / 'z' of a uniform
        mesh."""
        model = self._model
        if model.cells is None or not model.mesh.uniform:
            return False
        centres = model.cells.centers(axis)
        if centres is None:   # z of a 2D mesh
            return False
        index = int(np.searchsorted(centres, value))
        nearest = centres[max(0, index - 1):index + 1]
        return nearest.size > 0 and float(np.min(np.abs(nearest - value))) <= 1e-3 * step

    # ---- mouse: clicks, hit tests, draw tools ----
    def _handle_click(self, view_position, double, modifiers=QtCore.Qt.KeyboardModifier.NoModifier):
        if self._model.size_x is None:
            return
        tool = self._tool
        side_view = self._model.view != 'xy'
        if side_view and tool in ('point', 'polygon'):
            self._set_edit_message(_SIDE_VIEW_EDIT_HINT)
        elif tool == 'point':
            self._add_object('point', {'x': self._to_si(view_position.x()), 'y': self._to_si(view_position.y())})
        elif tool == 'polygon':
            if double:
                self._finish_polygon()
            else:
                self._polygon_vertices.append((view_position.x(), view_position.y()))
                self._update_polygon_preview(None)
        elif tool == 'select' and self.mode != 'field':
            # a double click must not toggle twice (side views: it picks the layer); field-view and profile clicks
            # never edit the model
            if double:
                if side_view:
                    self._pick_layer(view_position.y() * self._model.scale)
                return
            control = bool(modifiers & QtCore.Qt.KeyboardModifier.ControlModifier)
            shift = bool(modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier)
            self._select_at(view_position.x() * self._model.scale, view_position.y() * self._model.scale, control,
                            shift)

    def _select_at(self, x, y, control=False, shift=False):
        """With a selecting node current: toggle the eligible entity hit (Ctrl: only 'all'; Ctrl elsewhere selects the
        object instead, a miss only explains). Without one: select the object under (x, y) (scene point [m]: (u, v)
        of a side view); Shift adds it to / removes it from the selected objects."""
        document = self._document
        node = document.current_node
        try:
            wanted_kind = document.selection_kind(node) if node else None
        except (KeyError, ValueError):
            wanted_kind = None
        if wanted_kind is not None:
            entity = self._hit_entity(x, y, wanted_kind, self._feature_type_of(node))
            if entity is not None and (entity == 'all') == control:
                try:
                    document.toggle_selection_entity(node, entity)
                except (ValueError, KeyError, ExpressionError) as exc:
                    self._report_refused_edit(f'Toggle {entity}: {error_message(exc)}')
                return
            if not control:
                self._set_edit_message("Ctrl+click on empty space toggles 'all' (the whole domain)."
                                       if entity == 'all' else
                                       f'No eligible {wanted_kind} here; Ctrl+click selects the object.')
                return
        name = self._hit_object(x, y)
        if name is not None:
            if self._edit_message:
                self._set_edit_message('')     # drop a stale miss hint
            if shift and wanted_kind is None:
                document.toggle_geometry_group(name)
            else:
                document.select(('geometry', name))

    def _tolerance(self, pixels):
        """`pixels` screen pixels in metres at the current zoom."""
        pixel_width, pixel_height = self._view_box.viewPixelSize()
        return pixels * max(pixel_width, pixel_height) * self._model.scale

    def _nearest_outline(self, x, y, names, tolerance):
        """Object whose outline passes within tolerance of (x, y), nearest (later on ties); composites by probing."""
        model = self._model
        best_name, best_distance = None, tolerance
        for name in names:
            polylines = model.outlines.get(name, [])
            if polylines:
                distance = min(_polyline_distance(x, y, polyline) for polyline in polylines)
            elif GEOMETRY_KINDS[model.shapes[name].kind].composite and model.near_boundary(name, x, y, tolerance):
                distance = tolerance
            else:
                continue
            if distance <= best_distance:
                best_name, best_distance = name, distance
        return best_name

    def _feature_type_of(self, node):
        """FeatureType of a ('feature', physics, name) node, else None (its object kinds / face rules limit hits)."""
        if not node or node[0] != 'feature' or len(node) != 3:
            return None
        try:
            physics = self._document.spec.physics_by_name(node[1])
            return self._registry.physics_type(physics.type).feature_type(physics.feature(node[2]).type)
        except KeyError:
            return None

    def _hit_entity(self, x, y, kind, feature_type=None):
        """Entity of selection kind `kind` under (x, y) [m] that feature_type accepts (None: any), or None."""
        model = self._model
        object_kinds = feature_type.object_kinds if feature_type is not None else ()

        def eligible(names):
            return [name for name in names if not object_kinds or model.shapes[name].kind in object_kinds]

        if kind == 'boundary':
            tolerance = self._tolerance(_HIT_TOLERANCE_PX)
            if feature_type is None or feature_type.allow_outer_faces:
                distances = {face: _polyline_distance(x, y, segment)
                             for face, segment in model.face_segments().items()}
                face = min(distances, key=distances.get)
                if distances[face] <= tolerance:
                    return face
            if feature_type is not None and not feature_type.allow_interior:
                return None
            return self._nearest_outline(x, y, eligible(model.objects('domain', include_consumed=False)), tolerance)
        if kind == 'domain':
            if not model.inside_domain(x, y):
                return None
            for name in reversed(eligible(model.objects('domain', include_consumed=False))):
                if model.contains(name, x, y):
                    return name
            return None if object_kinds else 'all'
        if kind in ('point', 'line'):
            return self._nearest_outline(x, y, eligible(model.objects(kind)), self._tolerance(_NEAREST_TOLERANCE_PX))
        if kind == 'interface':   # outlines of unconsumed domain objects (geometry.interface_entities): no faces, no 'all'
            return self._nearest_outline(x, y, eligible(model.objects('domain', include_consumed=False)),
                                         self._tolerance(_HIT_TOLERANCE_PX))
        raise ValueError(f'unknown selection kind {kind!r}')

    def _hit_object(self, x, y):
        """Geometry object under (x, y) [m]: nearest point/line, else nearest outline, else last containing object."""
        model = self._model
        name = self._nearest_outline(x, y, model.objects('point') + model.objects('line'),
                                     self._tolerance(_NEAREST_TOLERANCE_PX))
        if name is None:
            name = self._nearest_outline(x, y, model.objects('domain'), self._tolerance(_HIT_TOLERANCE_PX))
        if name is None:
            name = next((candidate for candidate in reversed(model.objects('domain'))
                         if model.contains(candidate, x, y)), None)
        return name

    def _handle_drag(self, start, current, is_start, is_finish, modifiers):
        """Rubber band of the rectangle / circle / ellipse / line tools; adds the object when the drag ends."""
        if is_start:
            self._drag_cancelled = False       # a cancel only applies to the drag it interrupted
        if self._drag_cancelled or self._model.size_x is None:
            self._drag_cancelled = self._drag_cancelled and not is_finish
            return
        if self._model.view != 'xy':   # side views do not draw (v1)
            if is_start:
                self._set_edit_message(_SIDE_VIEW_EDIT_HINT)
            return
        kind = self._tool
        free = bool(modifiers & QtCore.Qt.KeyboardModifier.ShiftModifier)
        start, current = (start.x(), start.y()), (current.x(), current.y())
        params, preview = self._drawn_shape(kind, start, current, free)
        if self._rubber_band is None:
            self._rubber_band = pg.PlotCurveItem(pen=pg.mkPen(_DRAW_COLOR, width=2, style=QtCore.Qt.PenStyle.DashLine))
            self._rubber_band.setZValue(30)
            self._plot.addItem(self._rubber_band, ignoreBounds=True)
        self._rubber_band.setData(x=preview[:, 0], y=preview[:, 1])
        if not is_finish:
            return
        self._remove_rubber_band()
        pixel_width, pixel_height = self._view_box.viewPixelSize()
        dragged_pixels = max(abs(current[0] - start[0]) / pixel_width, abs(current[1] - start[1]) / pixel_height)
        if params is not None and dragged_pixels >= _MIN_DRAG_PX:
            self._add_object(kind, params)

    def _drawn_shape(self, kind, start, end, free):
        """(params [m] or None when degenerate, (N, 2) scene preview) of a rubber-band drag start -> end."""
        si = self._to_si
        if kind == 'rectangle':
            x0, x1 = sorted((start[0], end[0]))
            y0, y1 = sorted((start[1], end[1]))
            params = {'x0': si(x0, 'x'), 'y0': si(y0, 'y'), 'x1': si(x1, 'x'), 'y1': si(y1, 'y')}
            preview = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
            valid = params['x0'] != params['x1'] and params['y0'] != params['y1']
        elif kind == 'circle':
            radius = math.dist(start, end)
            params = {'cx': si(start[0]), 'cy': si(start[1]), 'r': si(radius)}
            preview = _ellipse_polyline(start[0], start[1], radius, radius)
            valid = params['r'] > 0
        elif kind == 'ellipse':
            center = (0.5 * (start[0] + end[0]), 0.5 * (start[1] + end[1]))
            semi_a, semi_b = 0.5 * abs(end[0] - start[0]), 0.5 * abs(end[1] - start[1])
            params = {'cx': si(center[0]), 'cy': si(center[1]), 'a': si(semi_a), 'b': si(semi_b), 'angle': 0.0}
            preview = _ellipse_polyline(center[0], center[1], semi_a, semi_b)
            valid = params['a'] > 0 and params['b'] > 0
        else:   # line
            end = end if free else _snap_segment(start, end)
            params = {'x0': si(start[0]), 'y0': si(start[1]), 'x1': si(end[0]), 'y1': si(end[1])}
            preview = np.array([start, end])
            valid = (params['x0'], params['y0']) != (params['x1'], params['y1'])
        return (params if valid else None), preview

    def _add_object(self, kind, params):
        layer = self._model.layer
        if layer is not None:   # 3D: drawn on the shown layer (exact bounds: rounding would split the layer)
            if kind in PRISM_KINDS:
                params = {**params, 'z0': layer[0], 'z1': layer[1]}
            elif kind in ('point', 'line'):
                params = {**params, 'z': self._model.layer_z}
        try:
            self._document.add_geometry(kind, params)
        except (ValueError, KeyError, ExpressionError) as exc:
            kind_text = GEOMETRY_KINDS[kind].label.lower() if kind in GEOMETRY_KINDS else kind
            self._report_refused_edit(f'Add {kind_text}: {error_message(exc)}')
            return
        self.set_tool('select')

    def _update_polygon_preview(self, cursor):
        """Polyline through the polygon vertices (plus the cursor position while hovering)."""
        points = self._polygon_vertices + ([cursor] if cursor is not None else [])
        if not points:
            return
        if self._polygon_preview is None:   # (dashed edges, vertex markers); the markers must not eat clicks
            self._polygon_preview = (
                pg.PlotCurveItem(pen=pg.mkPen(_DRAW_COLOR, width=2, style=QtCore.Qt.PenStyle.DashLine)),
                _PassiveScatter(symbol='o', size=6, brush=pg.mkBrush(_DRAW_COLOR), pen=pg.mkPen(None)))
            for item in self._polygon_preview:
                item.setZValue(30)
                self._plot.addItem(item, ignoreBounds=True)
        points = np.asarray(points, dtype=np.float64)
        for item in self._polygon_preview:
            item.setData(x=points[:, 0], y=points[:, 1])

    def _finish_polygon(self):
        """Close the polygon being drawn (double click / Enter) and add it."""
        if self._tool != 'polygon' or not self._polygon_vertices:
            return
        points = []
        for x, y in self._polygon_vertices:
            point = [self._to_si(x, 'x'), self._to_si(y, 'y')]
            if not points or point != points[-1]:
                points.append(point)
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        self._cancel_drawing()
        if len(points) < 3:
            self._set_edit_message('A polygon needs at least 3 distinct vertices.')
            return
        self._add_object('polygon', {'points': points})

    def _on_escape(self):
        """Esc cancels the shape being drawn, else returns to the select tool."""
        if self._polygon_vertices or self._rubber_band is not None:
            self._cancel_drawing()
        elif self._tool != 'select':
            self.set_tool('select')

    def _cancel_drawing(self):
        if self._rubber_band is not None:
            self._drag_cancelled = True        # ignore the rest of the drag in progress
        self._polygon_vertices = []
        if self._polygon_preview is not None:
            for item in self._polygon_preview:
                self._plot.removeItem(item)
            self._polygon_preview = None
        self._remove_rubber_band()

    def _remove_rubber_band(self):
        if self._rubber_band is not None:
            self._plot.removeItem(self._rubber_band)
            self._rubber_band = None

    # ---- line profile ----
    def _ensure_profile_roi(self):
        if self._profile_roi is not None or self._display is None:
            return
        x0, x1, y0, y1 = (value / self._model.scale for value in self._display[1])
        y_middle, margin = 0.5 * (y0 + y1), 0.1 * (x1 - x0)
        roi = pg.LineSegmentROI([(x0 + margin, y_middle), (x1 - margin, y_middle)],
                                pen=pg.mkPen(_PROFILE_COLOR, width=2))
        roi.setZValue(25)
        roi.sigRegionChanged.connect(self._emit_profile)
        self._plot.addItem(roi, ignoreBounds=True)
        self._profile_roi = roi
        self._emit_profile()

    def _remove_profile_roi(self):
        if self._profile_roi is not None:
            self._profile_roi.blockSignals(True)
            self._plot.removeItem(self._profile_roi)
            self._profile_roi = None

    def _emit_profile(self, *args):
        """profile_changed({'distance' [m], 'values', 'info', 'start', 'end'}) along the profile line."""
        if self._profile_roi is None or self._display is None:
            return
        start, end = (self._profile_roi.mapToParent(handle.pos()) for handle in self._profile_roi.getHandles()[:2])
        scale = self._model.scale
        start, end = (start.x() * scale, start.y() * scale), (end.x() * scale, end.y() * scale)
        field_data = self._current_field
        native = self._native   # the field's own cells (never the decimated display grid), viz.common's rule
        values, centres = ((native.values, (native.x_centers, native.y_centers)) if native is not None
                           else (np.asarray(field_data.values), (None, None)))
        distance, samples = line_profile(values, self._display[1], start, end, *centres,
                                         max_samples=_NATIVE_PROFILE_SAMPLES)[:2]
        resampled = getattr(field_data, 'native_shape', None) is not None   # a field resampled before it got here
        self.profile_changed.emit({'distance': distance, 'values': samples, 'info': field_data.info,
                                   'start': start, 'end': end, 'resampled': resampled})
