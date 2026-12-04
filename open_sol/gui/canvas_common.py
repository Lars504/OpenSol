"""Canvas names shared by ModelCanvas and its mixins (canvas_sweep, canvas_field_image, canvas_interaction): the
position params of movable objects, the side-view edit hint, the display pixel limit and _PassiveScatter."""
import pyqtgraph as pg

from ..app_state.canvas_scene import DISPLAY_PIXELS_MAX as _DISPLAY_PIXELS_MAX  # noqa: F401 (re-exported)

# Params that place an editable object; an expression in any of them locks the ROI
_POSITION_PARAMS = {'rectangle': ('x0', 'y0', 'x1', 'y1'), 'circle': ('cx', 'cy', 'r'),
                    'ellipse': ('cx', 'cy', 'a', 'b', 'angle'), 'polygon': ('points',), 'point': ('x', 'y'),
                    'line': ('x0', 'y0', 'x1', 'y1')}
_SIDE_VIEW_EDIT_HINT = 'Front / Side views select and highlight only: draw and move shapes in the Top (xy) view.'


class _PassiveScatter(pg.ScatterPlotItem):
    """Marker overlay that lets clicks through (ScatterPlotItem accepts clicks on its spots, so the ViewBox
    would never see a click on a glyph, a highlight or a polygon vertex)."""

    def mouseClickEvent(self, ev):
        ev.ignore()
