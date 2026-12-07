"""Canvas field image layer (a ModelCanvas mixin): the shown FieldData's view image (the visible window at the view's
pixel size, made again after a zoom or pan settles), colour bar levels and title (GUI thread, numpy only). The colour
scale, view window and title rules are app_state.canvas_field's (shared with the browser canvas)."""
import html
import math

from ..app_state.canvas_field import (color_scale, color_values, field_title, shown_colormap, view_image,
                                      view_window)
from ..app_state.mesh_texts import field_mesh_name


class FieldImageMixin:
    """ModelCanvas part of the field image layer (uses the canvas' _current_field, _cells, _plot, _view_box,
    _graphics, _colormap, _scene_rect and _reset_view_if_needed; items made in ModelCanvas.__init__)."""

    def _update_field_image(self):
        field_data = self._current_field
        if field_data is None:
            return
        cells = self._cells
        controls = self.plot_panel.axis_controls
        fixed_low, fixed_high = controls.color_limits()   # the Figure box's colour row
        scale = color_scale(field_data, cells.values, None, self._color_range, self._symmetric, fixed_low,
                            fixed_high, controls.color_log())
        controls.show_color_range(scale.auto_low, scale.auto_high)
        if scale.limits_invalid:
            controls.mark_color_limits_invalid()
        low, high = scale.low, scale.high
        self._field_log_floor = scale.log_floor
        self._colorbar.axis.setLogMode(scale.log)
        self._field_levels = (low, high)
        # the field's extent as the view bounds (the A button and the scale bar corner: the whole field), the view
        # image itself carries none
        self._field_bounds.setRect(self._scene_rect(cells.extent))
        cmap_name = shown_colormap(field_data, self._colormap_name)
        if cmap_name != self._colorbar_cmap:
            self._colorbar.setColorMap(self._colormap(cmap_name))
            self._colorbar_cmap = cmap_name
        self._colorbar.rounding = 10.0 ** math.floor(math.log10(high - low)) / 100.0
        self._colorbar.setLevels((low, high))
        self._reset_view_if_needed(self._model)
        self._field_title = None    # another view may have set the plot title meanwhile
        self._update_field_view(apply_style=False)   # at once: a stale image of the previous field must not linger
        self.plot_panel.apply()     # the new title in the figure style

    def _color_values(self, values):
        """Image values of field values on the colour scale (canvas_field.color_values)."""
        return color_values(values, self._field_log_floor)

    def _schedule_view(self, *args):
        """View range changed: the field's view image and the mesh's lines again once the zoom / pan settles."""
        if (self.mode == 'field' and self._cells is not None) or self._mesh_lines is not None:
            self._view_timer.start()

    def _update_field_view(self, apply_style=True):
        """The view image of the shown field (canvas_field.view_window: the visible window at the view's physical
        pixels) and the title naming its reduction."""
        field_data = self._current_field
        if self.mode != 'field' or field_data is None or not self._field_bounds.isVisible():
            self._field_image.hide()
            return
        scale = self._model.scale
        (u_lo, u_hi), (v_lo, v_hi) = ((lo * scale, hi * scale) for lo, hi in self._view_box.viewRange())
        ratio = self._graphics.devicePixelRatioF()   # physical screen pixels per logical one
        rect = self._view_box.boundingRect()
        pixels = (max(1.0, rect.width() * ratio), max(1.0, rect.height() * ratio))
        window = view_window(self._cells, (u_lo, u_hi, v_lo, v_hi), pixels)
        reduction = getattr(field_data, 'reduction', None)
        if window is None:
            self._field_image.hide()
        else:
            values, reduction = view_image(field_data, self._cells, window)
            self._field_image.setImage(self._color_values(values), autoLevels=False, levels=self._field_levels,
                                       rect=self._scene_rect(window.extent))
            self._field_image.show()
        spec = self._document.spec
        # the refinement level names only a refined mesh's field (results_study.results_level_text(report, mesh))
        level_text = self._results_level_text if field_mesh_name(field_data, spec) in self._results_meshes else ''
        title = html.escape(field_title(field_data, spec, level_text, reduction))
        if title != self._field_title:
            self._field_title = title
            self._plot.setTitle(title)
            if apply_style:
                self.plot_panel.apply()   # the title in the figure style
