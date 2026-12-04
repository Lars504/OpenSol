"""Canvas field image layer (a ModelCanvas mixin): the shown FieldData's display image, colour bar levels and the
zoomed detail image resampled after a zoom or pan (GUI thread, numpy only). The colour scale, detail window and title
rules are app_state.canvas_field's (shared with the browser canvas)."""
import html
import math

from ..app_state.canvas_field import color_scale, color_values, detail_window, field_title, shown_colormap
from ..app_state.mesh_texts import field_mesh_name


class FieldImageMixin:
    """ModelCanvas part of the field image layer (uses the canvas' _current_field, _display, _native, _plot,
    _view_box, _colormap, _scene_rect and _reset_view_if_needed; items made in ModelCanvas.__init__)."""

    def _update_field_image(self):
        field_data = self._current_field
        if field_data is None:
            return
        values, extent = self._display
        controls = self.plot_panel.axis_controls
        fixed_low, fixed_high = controls.color_limits()   # the Figure box's colour row
        scale = color_scale(field_data, values, self._native, self._color_range, self._symmetric, fixed_low,
                            fixed_high, controls.color_log())
        controls.show_color_range(scale.auto_low, scale.auto_high)
        if scale.limits_invalid:
            controls.mark_color_limits_invalid()
        low, high = scale.low, scale.high
        self._field_log_floor = scale.log_floor
        self._colorbar.axis.setLogMode(scale.log)
        self._field_levels = (low, high)
        self._field_image.setImage(self._color_values(values), autoLevels=False, levels=(low, high),
                                   rect=self._scene_rect(extent))
        cmap_name = shown_colormap(field_data, self._colormap_name)
        if cmap_name != self._colorbar_cmap:
            self._colorbar.setColorMap(self._colormap(cmap_name))
            self._colorbar_cmap = cmap_name
        self._colorbar.rounding = 10.0 ** math.floor(math.log10(high - low)) / 100.0
        self._colorbar.setLevels((low, high))
        spec = self._document.spec
        # the refinement level names only a refined mesh's field (results_study.results_level_text(report, mesh))
        level_text = self._results_level_text if field_mesh_name(field_data, spec) in self._results_meshes else ''
        self._plot.setTitle(html.escape(field_title(field_data, spec, level_text)))
        self._reset_view_if_needed(self._model)
        self._update_field_detail()   # at once: a stale detail of the previous field must not linger
        self.plot_panel.apply()       # the new title in the figure style

    def _color_values(self, values):
        """Image values of field values on the colour scale (canvas_field.color_values)."""
        return color_values(values, self._field_log_floor)

    def _schedule_field_detail(self, *args):
        """View range changed: resample the detail image once the zoom / pan settles (field view, native cells)."""
        if self.mode == 'field' and self._native is not None:
            self._detail_timer.start()
        elif self._detail_image.isVisible():
            self._detail_image.hide()

    def _update_field_detail(self):
        """Non-uniform field: its native cells resampled onto the visible range (canvas_field.detail_window), drawn
        over the whole-window image; hidden where that image already resolves the visible cells."""
        native = self._native
        if self.mode != 'field' or native is None or self._display is None or not self._field_image.isVisible():
            self._detail_image.hide()
            return
        values, extent = self._display
        scale = self._model.scale
        (u_lo, u_hi), (v_lo, v_hi) = ((lo * scale, hi * scale) for lo, hi in self._view_box.viewRange())
        ratio = self._graphics.devicePixelRatioF()   # physical screen pixels per logical one
        screen_pixel = tuple(size * scale / ratio for size in self._view_box.viewPixelSize())
        window = detail_window(values, extent, native, (u_lo, u_hi, v_lo, v_hi), screen_pixel)
        if window is None:
            self._detail_image.hide()
            return
        lo_x, hi_x, lo_y, hi_y, n_x, n_y = window
        self._detail_image.setImage(self._color_values(native.resample(lo_x, hi_x, lo_y, hi_y, n_x, n_y)),
                                    autoLevels=False,
                                    levels=self._field_levels, rect=self._scene_rect((lo_x, hi_x, lo_y, hi_y)))
        self._detail_image.show()
