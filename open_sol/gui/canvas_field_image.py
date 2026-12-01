"""Canvas field image layer (a ModelCanvas mixin): the shown FieldData's display image, colour bar levels and the
zoomed detail image resampled after a zoom or pan (GUI thread, numpy only)."""
import html
import math

import numpy as np

from ..viz.common import color_limits
from .forms import display_label
from .helpers import field_mesh_name, several_meshes
from .canvas_common import _DISPLAY_PIXELS_MAX

_DETAIL_MARGIN = 0.25          # detail image: the visible range padded by this fraction of the view per side


def _finest_cell(centers, lo, hi):
    """Smallest centre spacing among the cells overlapping [lo, hi] [m] (inf for a single cell)."""
    first = max(0, int(np.searchsorted(centers, lo)) - 1)
    last = min(centers.size - 1, int(np.searchsorted(centers, hi)))
    spacing = np.diff(centers[first:last + 1])
    return float(spacing.min()) if spacing.size else math.inf


class FieldImageMixin:
    """ModelCanvas part of the field image layer (uses the canvas' _current_field, _display, _native, _plot,
    _view_box, _colormap, _scene_rect and _reset_view_if_needed; items made in ModelCanvas.__init__)."""

    def _update_field_image(self):
        field_data = self._current_field
        if field_data is None:
            return
        values, extent = self._display
        info = field_data.info
        symmetric = info.signed if self._symmetric is None else self._symmetric
        limit_values = self._native.values if self._native is not None else values   # every native cell counts
        low, high = color_limits(limit_values if self._color_range is None else self._color_range, symmetric)
        self.plot_panel.axis_controls.show_color_range(low, high)
        fixed_low, fixed_high = self.plot_panel.axis_controls.color_limits()   # the Figure box's colour row
        chosen_low = low if fixed_low is None else fixed_low
        chosen_high = high if fixed_high is None else fixed_high
        if chosen_low < chosen_high:
            low, high = chosen_low, chosen_high
        elif fixed_low is not None or fixed_high is not None:
            self.plot_panel.axis_controls.mark_color_limits_invalid()
        log_scale = self.plot_panel.axis_controls.color_log() and high > 0.0
        self._field_log_floor = None
        if log_scale:
            if low <= 0.0:   # start at the field's smallest positive value, at least a decade below the highest
                field_values = np.asarray(limit_values, dtype=np.float64)
                positive = field_values[np.isfinite(field_values) & (field_values > 0.0)]
                low = float(positive.min()) if positive.size else high * 1e-6
                low = min(low, high * 0.1)
            self._field_log_floor = low
            low, high = math.log10(low), math.log10(high)
        self._colorbar.axis.setLogMode(log_scale)
        self._field_levels = (low, high)
        self._field_image.setImage(self._color_values(values), autoLevels=False, levels=(low, high),
                                   rect=self._scene_rect(extent))
        cmap_name = self._colormap_name or info.cmap
        if cmap_name != self._colorbar_cmap:
            self._colorbar.setColorMap(self._colormap(cmap_name))
            self._colorbar_cmap = cmap_name
        self._colorbar.rounding = 10.0 ** math.floor(math.log10(high - low)) / 100.0
        self._colorbar.setLevels((low, high))
        unit = f' ({info.unit})' if info.unit and info.unit != '1' else ''
        time_text = f'  |  {display_label(field_data.time_label)}' if field_data.time_label else ''
        spec = self._document.spec
        mesh_name = field_mesh_name(field_data, spec) if several_meshes(spec) else ''
        mesh_text = f"  |  mesh '{mesh_name}'" if mesh_name else ''
        # mesh refinement: the session's state and last-level snapshots (kept earlier levels are labelled 'level k: ')
        level_text = (f'  |  {self._results_level_text}' if self._results_level_text
                      and not str(field_data.time_label or '').startswith('level ') else '')
        self._plot.setTitle(html.escape(f'{field_data.physics}: {info.label}{unit}{time_text}{mesh_text}{level_text}'))
        self._reset_view_if_needed(self._model)
        self._update_field_detail()   # at once: a stale detail of the previous field must not linger
        self.plot_panel.apply()       # the new title in the figure style

    def _color_values(self, values):
        """Image values of field values on the colour scale: as they are, or log10 with values below the log floor
        (zero, negative) at the floor."""
        if self._field_log_floor is None:
            return values
        return np.log10(np.maximum(np.asarray(values, dtype=np.float64), self._field_log_floor))

    def _schedule_field_detail(self, *args):
        """View range changed: resample the detail image once the zoom / pan settles (field view, native cells)."""
        if self.mode == 'field' and self._native is not None:
            self._detail_timer.start()
        elif self._detail_image.isVisible():
            self._detail_image.hide()

    def _update_field_detail(self):
        """Non-uniform field: its native cells resampled onto the visible range (padded by _DETAIL_MARGIN) at the
        coarser of half the finest visible cell and a screen pixel, drawn over the whole-window image; hidden where
        that image already resolves the visible cells."""
        native = self._native
        if self.mode != 'field' or native is None or self._display is None or not self._field_image.isVisible():
            self._detail_image.hide()
            return
        values, (x0, x1, y0, y1) = self._display
        scale = self._model.scale
        (u_lo, u_hi), (v_lo, v_hi) = ((lo * scale, hi * scale) for lo, hi in self._view_box.viewRange())
        lo_x, hi_x, lo_y, hi_y = max(x0, u_lo), min(x1, u_hi), max(y0, v_lo), min(y1, v_hi)
        if lo_x >= hi_x or lo_y >= hi_y:
            self._detail_image.hide()
            return
        ratio = self._graphics.devicePixelRatioF()   # physical screen pixels per logical one
        screen_x, screen_y = (size * scale / ratio for size in self._view_box.viewPixelSize())
        base_x, base_y = (x1 - x0) / values.shape[0], (y1 - y0) / values.shape[1]
        pixel_x = min(base_x, max(0.5 * _finest_cell(native.x_centers, lo_x, hi_x), screen_x))
        pixel_y = min(base_y, max(0.5 * _finest_cell(native.y_centers, lo_y, hi_y), screen_y))
        if pixel_x >= base_x and pixel_y >= base_y:   # the whole-window image resolves this range already
            self._detail_image.hide()
            return
        margin_x, margin_y = _DETAIL_MARGIN * (u_hi - u_lo), _DETAIL_MARGIN * (v_hi - v_lo)
        lo_x, hi_x = max(x0, lo_x - margin_x), min(x1, hi_x + margin_x)
        lo_y, hi_y = max(y0, lo_y - margin_y), min(y1, hi_y + margin_y)
        n_x, n_y = max(1, math.ceil((hi_x - lo_x) / pixel_x)), max(1, math.ceil((hi_y - lo_y) / pixel_y))
        shrink = math.sqrt(min(1.0, _DISPLAY_PIXELS_MAX / (n_x * n_y)))
        n_x, n_y = max(1, int(n_x * shrink)), max(1, int(n_y * shrink))
        self._detail_image.setImage(self._color_values(native.resample(lo_x, hi_x, lo_y, hi_y, n_x, n_y)),
                                    autoLevels=False,
                                    levels=self._field_levels, rect=self._scene_rect((lo_x, hi_x, lo_y, hi_y)))
        self._detail_image.show()
