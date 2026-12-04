"""Canvas editing interaction (a ModelCanvas mixin): the editable ROI of the current object, clicks and hit tests,
the draw tools (rubber band, polygon) and the line profile ROI (GUI thread)."""
import math

import numpy as np
from PySide6 import QtCore, QtWidgets
import pyqtgraph as pg

from ..app_state.canvas_edit import (DRAW_COLOR as _DRAW_COLOR, MIN_DRAG_PX as _MIN_DRAG_PX, PROFILE_COLOR as
                                     _PROFILE_COLOR, ROI_COLOR as _ROI_COLOR, add_drawn_object, commit_roi,
                                     default_profile_line, drawn_shape, point_params, polygon_params, roi_geometry,
                                     roi_target, select_at)
from ..viz.common import line_profile
from .canvas_common import _PassiveScatter, _SIDE_VIEW_EDIT_HINT

_NATIVE_PROFILE_SAMPLES = 20_000   # drawn line profiles (exact field cells): at most this many samples


class InteractionMixin:
    """ModelCanvas part of the ROI and draw-tool interaction (uses the canvas' _document, _model, _plot,
    _view_box, _tool, set_tool, _schedule_refresh, _set_edit_message and _report_refused_edit; _CanvasViewBox routes
    clicks and drags to _handle_click / _handle_drag)."""

    # ---- editable ROI ----
    def _sync_roi(self, model):
        """Editable ROI for the current ('geometry', name) node (canvas_edit.roi_target), recreated from the spec
        values on every redraw (never during a drag: the document changes only on change-finished)."""
        target_shape, self._roi_hint = roi_target(self._document.spec, self._document.current_node, model, self.mode)
        self._remove_roi()
        if target_shape is not None:
            self._create_roi(target_shape)

    def _create_roi(self, shape):
        values = roi_geometry(shape, self._model.scale)   # scene units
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
            roi = pg.EllipseROI(self._ellipse_origin(values, values['angle']),
                                (2 * values['a'], 2 * values['b']), angle=values['angle'], pen=pen)
        elif kind == 'polygon':
            roi = pg.PolyLineROI(values['points'], closed=True, pen=pen)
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
        """One document.mutate('geometry', ...) with the ROI's position (canvas_edit.commit_roi; on change-finished
        only)."""
        if self._roi is None:
            return
        name, kind = self._roi_target
        free = bool(QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        try:
            commit_roi(self._document, self._model, name, kind, self._roi_geometry(kind),
                       self._view_box.viewPixelSize(), free, origin=self)
        except ValueError as exc:
            self._report_refused_edit(str(exc))
        self._schedule_refresh()      # snaps the ROI to the stored (rounded) values

    def _roi_geometry(self, kind):
        """The ROI's handles in scene units (canvas_edit.roi_geometry's keys)."""
        roi = self._roi
        if kind == 'rectangle':
            position, size = roi.pos(), roi.size()
            return {'x0': position.x(), 'y0': position.y(), 'x1': position.x() + size.x(),
                    'y1': position.y() + size.y()}
        if kind in ('circle', 'ellipse'):
            size = roi.size()
            center = roi.mapToParent(QtCore.QPointF(0.5 * size.x(), 0.5 * size.y()))
            if kind == 'circle':
                return {'cx': center.x(), 'cy': center.y(), 'r': 0.5 * abs(size.x())}
            return {'cx': center.x(), 'cy': center.y(), 'a': 0.5 * abs(size.x()), 'b': 0.5 * abs(size.y()),
                    'angle': roi.angle()}
        if kind == 'polygon':
            return {'points': [(vertex.x(), vertex.y()) for vertex in
                               (roi.mapToParent(handle.pos()) for handle in roi.getHandles())]}
        if kind == 'line':
            start, end = (roi.mapToParent(handle.pos()) for handle in roi.getHandles()[:2])
            return {'x0': start.x(), 'y0': start.y(), 'x1': end.x(), 'y1': end.y()}
        position = roi.pos()
        return {'x': position.x(), 'y': position.y()}

    # ---- mouse: clicks, hit tests, draw tools ----
    def _handle_click(self, view_position, double, modifiers=QtCore.Qt.KeyboardModifier.NoModifier):
        if self._model.size_x is None:
            return
        tool = self._tool
        side_view = self._model.view != 'xy'
        if side_view and tool in ('point', 'polygon'):
            self._set_edit_message(_SIDE_VIEW_EDIT_HINT)
        elif tool == 'point':
            self._add_object('point', point_params(self._model, (view_position.x(), view_position.y()),
                                                   min(self._view_box.viewPixelSize())))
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
        """A select-tool click at (x, y) (scene point [m]: (u, v) of a side view; canvas_edit.select_at)."""
        try:
            hint = select_at(self._document, self._model, x, y, self._tolerance(1), control, shift)
        except ValueError as exc:
            self._report_refused_edit(str(exc))
            return
        if hint is not None and (hint or self._edit_message):
            self._set_edit_message(hint)

    def _tolerance(self, pixels):
        """`pixels` screen pixels in metres at the current zoom."""
        pixel_width, pixel_height = self._view_box.viewPixelSize()
        return pixels * max(pixel_width, pixel_height) * self._model.scale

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
        """(params [m] or None when degenerate, (N, 2) scene preview) of a rubber-band drag (canvas_edit.drawn_shape)."""
        return drawn_shape(self._model, kind, start, end, free, min(self._view_box.viewPixelSize()))

    def _add_object(self, kind, params):
        try:
            add_drawn_object(self._document, self._model, kind, params)
        except ValueError as exc:
            self._report_refused_edit(str(exc))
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
        """Close the polygon being drawn (double click / Enter) and add it (canvas_edit.polygon_params)."""
        if self._tool != 'polygon' or not self._polygon_vertices:
            return
        params, message = polygon_params(self._model, self._polygon_vertices, min(self._view_box.viewPixelSize()))
        self._cancel_drawing()
        if params is None:
            self._set_edit_message(message)
            return
        self._add_object('polygon', params)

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
        scale = self._model.scale
        roi = pg.LineSegmentROI([(x / scale, y / scale) for x, y in default_profile_line(self._display[1])],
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
