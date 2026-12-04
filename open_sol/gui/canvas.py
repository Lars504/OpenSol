"""ModelCanvas: geometry, mesh and field views of a ModelDocument (pyqtgraph) with editable ROIs and draw tools.
GUI thread only: CPU geometry (numpy), document.mesh_estimate(name) of the active mesh, triangle line sets of the
mesh_preview store and FieldData from the worker; never cupy. Sweep sliders, the field image layer and the ROI /
draw tools are mixins (canvas_sweep, canvas_field_image, canvas_interaction)."""
import html
from dataclasses import replace

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from ..app_state import canvas_texts
from ..app_state.canvas_sweep import BUILD_MESH_TIP, MODEL_VALUES_TIP
from ..app_state.canvas_field import (DETAIL_DELAY_MS, dark_field, field_readout,
                                      uniform_tick_strings as _uniform_tick_strings)
from ..app_state.canvas_model import (INTERFACE_OUTLINE_SAMPLES as _INTERFACE_OUTLINE_SAMPLES, VIEW_CUT_AXIS as
                                      _VIEW_CUT_AXIS, VIEWS as _VIEWS, TetrahedronCutCache, absorbing_layer, cut_position,
                                      cut_tolerance, element_window_extent, evaluate, evaluation_inputs, fit_box,
                                      fit_state, grid_line_segments, layer_choices, mapped_mesh_polylines, node_view,
                                      picked_layer, side_band as _side_band, spin_axis, split_markers as
                                      _split_markers, tensor_grid_lines, tetrahedron_cut_plane, view_is_stale)
from ..app_state.canvas_scene import CATEGORY_COLORS, MATERIAL_COLORS  # noqa: F401 (re-exported: preview_3d)
from ..app_state.canvas_scene import display_grid as _display_grid
from ..app_state.canvas_scene import (FACE_LABEL_COLOR as _FACE_LABEL_COLOR, HIGHLIGHT_COLOR, CellFrame as _CellFrame,
                                      channel_glyph_type, enabled_features as _enabled_features, face_texts,
                                      glyph_color, glyph_geometry, glyph_symbol, highlight_request,
                                      material_color as _material_color)
from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.geometry import GEOMETRY_KINDS, expand_entities, preview_pixel_centers
from ..model.interface_sampling import interface_objects, interface_selection, object_outline
from ..model.schema import known_physics
from .document import mesh_of_node
from .forms import rich_tooltip, wrapped_label
from .helpers import field_mesh_name
from .plot_controls import PlotPanel, log_tick_strings
from .canvas_common import _POSITION_PARAMS, _PassiveScatter
from .canvas_field_image import FieldImageMixin
from .canvas_interaction import InteractionMixin
from .canvas_sweep import SweepSlidersMixin

TOOLS = ('select', 'rectangle', 'circle', 'ellipse', 'polygon', 'point', 'line', 'profile')
_DRAG_TOOLS = frozenset({'rectangle', 'circle', 'ellipse', 'line'})
DRAGGABLE_KINDS = frozenset(_POSITION_PARAMS)   # geometry kinds the canvas can move (settings panel drag hint)

# colours, glyph symbols, the evaluated model, view rules and texts the browser canvas shares: app_state.canvas_scene,
# canvas_model, canvas_texts, canvas_field
_PG_SYMBOLS = {'star': 'star', 'circle': 'o', 'diamond': 'd'}    # canvas_scene.glyph_symbol -> pyqtgraph symbol
_GLYPH_PEN_STYLES = {'solid': QtCore.Qt.PenStyle.SolidLine, 'dash': QtCore.Qt.PenStyle.DashLine,
                     'dashdot': QtCore.Qt.PenStyle.DashDotLine}
_HOVER_COLOR = '#00a8d8'                # hovered settings selection entry / model tree node (dashed)
_CUT_LINE_COLOR = '#7a3db8'
_LAYER_SHADE_RGBA = (0, 80, 200, 30)
_INFO_BOX_MIN_LINES = 2        # text lines always kept below the plot (banner, mesh badge, legend; more scroll)
_MIN_FRAME_FRACTION = 0.5      # fitted view frame: each side at least this fraction of the largest it can be
_COLORBAR_AXIS_WIDTH = 64     # px of the colour bar's tick labels, fixed so new levels do not resize the plot


def _rgba(color, alpha=255):
    qcolor = QtGui.QColor(color)
    return qcolor.red(), qcolor.green(), qcolor.blue(), alpha


def _plain_html(lines):
    """Plain legend lines of app_state.canvas_texts escaped for the rich-text legend."""
    return [html.escape(line) for line in lines]


class _CanvasViewBox(pg.ViewBox):
    """ViewBox routing left clicks and left drags of the draw tools to the canvas (pan / menu otherwise)."""

    def __init__(self, canvas):
        super().__init__()
        self._canvas = canvas

    def mouseClickEvent(self, ev):
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            ev.accept()
            self._canvas._handle_click(self.mapSceneToView(ev.scenePos()), ev.double(), ev.modifiers())
        else:
            super().mouseClickEvent(ev)

    def mouseDragEvent(self, ev, axis=None):
        if axis is None and ev.button() == QtCore.Qt.MouseButton.LeftButton and self._canvas.tool in _DRAG_TOOLS:
            ev.accept()
            self._canvas._handle_drag(self.mapSceneToView(ev.buttonDownScenePos()),
                                      self.mapSceneToView(ev.scenePos()), ev.isStart(), ev.isFinish(), ev.modifiers())
        else:
            super().mouseDragEvent(ev, axis)


class _PlotArea(QtWidgets.QWidget):
    """Layout-free holder of the plot and the text box below it, placed by ModelCanvas._place_plot (so a child's
    size never sets the canvas minimum)."""
    resized = QtCore.Signal()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit()


class ModelCanvas(SweepSlidersMixin, FieldImageMixin, InteractionMixin, QtWidgets.QWidget):
    """Central view: geometry (materials, PML, labels, glyphs, editable ROI), mesh, or a FieldData with colour bar."""

    cursor_info = QtCore.Signal(str)
    tool_changed = QtCore.Signal(str)
    profile_changed = QtCore.Signal(object)
    edit_refused = QtCore.Signal(str)   # a refused document edit (also in the banner); hints stay banner-only
    # field view, 3D: View / cut edited -> (cut axis 'x' | 'y' | 'z', position [m] or None = keep / middle); the
    # Results panel's cut plane follows and the field it fetches sets the view
    field_cut_requested = QtCore.Signal(str, object)
    view_in_browser_requested = QtCore.Signal()   # field view button: MainWindow writes and opens the web page

    def __init__(self, document, registry, parent=None):
        super().__init__(parent)
        self._document = document
        self._registry = registry
        self.mode = 'geometry'                 # 'geometry' | 'mesh' | 'field'
        self._node_view = None                 # view chosen by the selected Mesh / Results node (leaving it: geometry)
        self._tool = 'select'
        self._current_field = None
        self._display = None                   # (values, extent [m]) of the current field on a uniform grid
        self._native = None                    # canvas_scene.NativeCells of a non-uniform current field (detail, hover, profile)
        self._field_levels = (0.0, 1.0)        # colour levels of the shown field (the detail image uses them too)
        self._field_log_floor = None           # log colour scale: smallest value shown (levels are log10), else None
        self._colormap_name = None             # None -> FieldInfo.cmap
        self._symmetric = None                 # None -> FieldInfo.signed
        self._color_range = None               # values whose colour limits replace the field's own (replay), or None
        self._colormaps = {}
        self._colorbar_cmap = None
        self._outlines_dark = False            # object outlines drawn light (over a dark field colormap)
        self._refresh_pending = False
        self._full_redraw_needed = True        # False: only the selection changed since the last _redraw
        self._edit_message = ''
        self._roi_hint = ''
        self._base_legend = []                 # legend lines of the last _redraw without the ROI hint
        self._view_key = None
        self._view_sweep_value = None          # sweep values of the last fit (_reset_view_if_needed)
        self._box_aspect = None                # plot frame height / width of the last fit (None: fill the area)
        self._overlay_items = []
        self._highlight_items = []             # selection highlight overlays (rebuilt by _redraw_selection)
        self._hover_items = []                 # hover highlight overlays (rebuilt by _redraw_hover)
        self._hover_request = ([], False)      # (entities, fill domains) of the hovered settings entry / tree node
        self._roi = None
        self._roi_target = None                # (object name, kind) of the editable ROI
        self._profile_roi = None
        self._rubber_band = None
        self._drag_cancelled = False
        self._polygon_vertices = []            # scene coordinates of the polygon being drawn
        self._polygon_preview = None           # (edge curve, vertex markers) while a polygon is drawn

        self._banner = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        self._banner.setStyleSheet('background:#fff3cd; color:#664d03; border:1px solid #ffe69c; padding:4px;')
        self._banner.hide()
        self._legend = wrapped_label(text_format=QtCore.Qt.TextFormat.RichText)
        self._legend.setStyleSheet('color:#333; padding:2px;')
        # names the active mesh (mesh view; every view with several meshes)
        self._mesh_badge = wrapped_label(text_format=QtCore.Qt.TextFormat.RichText)
        self._mesh_badge.hide()
        self._show_field_mesh = False          # the field view draws its field's mesh lines (Results 'Show mesh')
        self._results_meshes = {}              # mesh refinement: {mesh name: estimate} of the results' last level
        self._results_level_text = ''          # 'mesh refinement level k' of _results_meshes ('' without)
        # sweep sliders (_shown_sweep_value: the running value, else in the field view the results' value, else the
        # slider choices; None = the document's parameters)
        self._running_sweep_value = None       # (parameter, value) of the running sweep's value (set_sweep_value)
        self._results_sweep_value = None       # (parameter, value) the shown results belong to (field view only)
        self._sweep_choice = {}                # parameter -> chosen sweep value index (missing = the model value)
        self._sweep_axes = ()                  # ((parameter, (values...)), ...) the sliders show (_sweep_axes)
        self._sweep_rows = {}                  # parameter -> (slider, value label)
        self._sweep_box = QtWidgets.QWidget()
        self._sweep_layout = QtWidgets.QGridLayout(self._sweep_box)
        self._sweep_layout.setContentsMargins(4, 2, 4, 2)
        self._sweep_layout.setColumnStretch(1, 1)
        self._sweep_mesh_button = QtWidgets.QPushButton('Build mesh')
        self._sweep_mesh_button.setToolTip(rich_tooltip(BUILD_MESH_TIP))
        self._sweep_mesh_button.clicked.connect(self._build_sweep_mesh)
        self._sweep_reset_button = QtWidgets.QPushButton('Model values')
        self._sweep_reset_button.setToolTip(rich_tooltip(MODEL_VALUES_TIP))
        self._sweep_reset_button.clicked.connect(self._reset_sweep_choice)
        self._sweep_buttons = QtWidgets.QWidget()   # kept across row rebuilds (_rebuild_sweep_rows)
        buttons_layout = QtWidgets.QHBoxLayout(self._sweep_buttons)
        buttons_layout.setContentsMargins(0, 0, 0, 0)
        buttons_layout.addWidget(self._sweep_reset_button)
        buttons_layout.addWidget(self._sweep_mesh_button)
        self._sweep_status = wrapped_label()
        self._sweep_box.hide()
        self._mesh_store = None               # mesh_preview.ElementMeshStore: built / previewed element meshes
        self._tetrahedron_cut_cache = TetrahedronCutCache()   # cut segments of the last tetrahedron draw
        self._layer = None                     # 3D: (z_lo, z_hi) of the edited layer, None = all layers
        self._view = 'xy'                      # 3D: chosen view (_VIEWS); the field view follows the field's cut
        self._last_side_view = None            # side view whose cut line the top view draws (None: none chosen yet)
        self._cuts = {}                        # cut axis 'x' / 'y' -> chosen cut position [m] (missing: mid-domain)
        self._stretch_z = False                # side views: z scaled to fill the view (aspect unlocked)
        self._view_combo = QtWidgets.QComboBox()
        for view, label in _VIEWS:
            self._view_combo.addItem(label, view)
        self._view_combo.setToolTip(rich_tooltip(
            '3D models: Top shows one layer of the stack (or every footprint) and is where shapes are drawn and '
            'moved. Front and Side show the vertical cut through the model at the chosen y or x: select and highlight '
            'there; z faces can be clicked. Showing a result field, it chooses the cut plane of the Results panel.'))
        self._view_combo.currentIndexChanged.connect(self._on_view_changed)
        self._layer_label = QtWidgets.QLabel('Layer:')
        self._layer_combo = QtWidgets.QComboBox()
        self._layer_combo.setToolTip(rich_tooltip(
            '3D models: the layer of the stack shown and edited. Objects drawn while a layer is chosen get its bottom '
            'and top height; "All layers" shows every object\'s footprint and draws full-height objects.'))
        self._layer_combo.currentIndexChanged.connect(self._on_layer_changed)
        self._cut_label = QtWidgets.QLabel()
        self._cut_spin = QtWidgets.QDoubleSpinBox()
        self._cut_spin.setDecimals(4)
        self._cut_spin.setKeyboardTracking(False)
        self._cut_spin.setToolTip(rich_tooltip('Position of the cut shown (a result field in the Top view: its height '
                                               'z). The arrows step one mesh cell; a vertical cut is the dashed line '
                                               'of the Top view, which can be dragged.'))
        self._cut_spin.valueChanged.connect(self._on_cut_changed)
        self._stretch_check = QtWidgets.QCheckBox('Stretch z')
        self._stretch_check.setToolTip(rich_tooltip('Scale the height to fill the view, so thin layers become '
                                                    'visible. The z axis is then not to scale with the horizontal '
                                                    'axis.'))
        self._stretch_check.toggled.connect(self._on_stretch_toggled)
        self._view_row = QtWidgets.QWidget()
        view_layout = QtWidgets.QHBoxLayout(self._view_row)
        view_layout.setContentsMargins(4, 0, 4, 0)
        view_layout.addWidget(QtWidgets.QLabel('View:'))
        view_layout.addWidget(self._view_combo)
        view_layout.addWidget(self._layer_label)
        view_layout.addWidget(self._layer_combo, 1)
        for widget in (self._cut_label, self._cut_spin, self._stretch_check):
            view_layout.addWidget(widget)
        view_layout.addStretch()
        self._view_row.hide()

        self._graphics = pg.GraphicsLayoutWidget()
        self._view_box = _CanvasViewBox(self)
        self._plot = self._graphics.addPlot(row=0, col=0, viewBox=self._view_box)
        # never locked: the fit gives equal scales where the frame allows (_place_plot); a wheel over an axis zooms it
        self._plot.setAspectLocked(False)
        title_label = self._plot.titleLabel
        fit_title = title_label.updateMin

        def fit_title_height_only():
            fit_title()
            title_label.setMinimumWidth(0)   # a long title may overflow its row, never widen the plot off screen

        title_label.updateMin = fit_title_height_only
        self._material_image = pg.ImageItem(axisOrder='col-major')
        self._field_image = pg.ImageItem(axisOrder='col-major')
        self._highlight_image = pg.ImageItem(axisOrder='col-major')
        self._hover_image = pg.ImageItem(axisOrder='col-major')
        for item, z_value in ((self._material_image, -20), (self._field_image, -10), (self._hover_image, 13),
                              (self._highlight_image, 14)):
            item.setZValue(z_value)
            item.hide()
            self._plot.addItem(item)
        # native cells of a graded field resampled to the zoomed range, over the whole-window image (no view bounds:
        # the A button still fits the whole field)
        self._detail_image = pg.ImageItem(axisOrder='col-major')
        self._detail_image.setZValue(-9)
        self._detail_image.hide()
        self._plot.addItem(self._detail_image, ignoreBounds=True)
        self._colorbar = pg.ColorBarItem(values=(0.0, 1.0), colorMap=self._colormap('viridis'),
                                         interactive=False, width=16)
        self._colorbar.setImageItem([self._field_image, self._detail_image])
        # always in the layout (transparent without a field), so showing it never resizes or shifts the plot
        self._colorbar.axis.setWidth(_COLORBAR_AXIS_WIDTH)
        colorbar_axis = self._colorbar.axis   # log colour scale: levels are log10 values, labels 10ⁿ
        colorbar_axis.tickStrings = lambda values, scale, spacing: (
            log_tick_strings(values, scale) if colorbar_axis.logMode else _uniform_tick_strings(values, scale, spacing))
        self._graphics.addItem(self._colorbar, row=0, col=1)
        self._colorbar.setOpacity(0.0)
        self._view_box.sigResized.connect(self._align_colorbar)
        self._colorbar.vb.sigResized.connect(self._align_colorbar)
        # Axes / Labels / Exports of the figure (shown in the Results Field tab); it replaces the plot's axes
        self.plot_panel = PlotPanel(self._graphics, title='Figure', settings_key='canvas_plot_style',
                                    plot_item=self._plot, embed_plot=False, curves_tab=False, log_axes=False,
                                    colorbar=self._colorbar, scene_export=True)
        self.plot_panel.axis_controls.color_changed.connect(self._update_field_image)
        metrics = self.fontMetrics()   # fixed tick-label width: zooming never resizes the frame
        self._plot.getAxis('left').setWidth(metrics.horizontalAdvance('-0000.00') + metrics.height() + 14)
        self._detail_timer = QtCore.QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(DETAIL_DELAY_MS)
        self._detail_timer.timeout.connect(self._update_field_detail)
        self._view_box.sigRangeChanged.connect(self._schedule_field_detail)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self._view_row)
        # plot frame tight to the fitted range at the top, the text box in the rest below: text never moves the plot
        self._plot_area = _PlotArea()
        layout.addWidget(self._plot_area, 1)
        self._graphics.setParent(self._plot_area)
        info_widget = QtWidgets.QWidget()
        info_layout = QtWidgets.QVBoxLayout(info_widget)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(2)
        for label in (self._banner, self._mesh_badge, self._legend, self._sweep_box):
            info_layout.addWidget(label)
        info_layout.addStretch()
        self._info_box = QtWidgets.QScrollArea(self._plot_area)
        self._info_box.setWidgetResizable(True)
        self._info_box.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._info_box.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._info_box.setWidget(info_widget)
        self._info_min_height = metrics.lineSpacing() * _INFO_BOX_MIN_LINES + 8
        # over the plot's top-right corner (title row), field view only (_update_browser_button)
        self._browser_button = QtWidgets.QToolButton(self._plot_area)
        self._browser_button.setText('View in browser')
        self.browser_button_tooltip = rich_tooltip(   # also on the Results Field tab's View in browser
            'Open the shown field in the web browser, to turn, zoom and colour it: a 2D map or the 3D cut planes in '
            'place; stored snapshots become frames (time snapshots play). A DFT map shown from the DFT tab opens its '
            'intensity at every monitored frequency; a field of a physics that computes mode shapes opens the mode '
            'animation beside the band diagram. The page is self-contained; it is written to a temporary folder, so '
            'save a copy from the browser to keep it. Needs a finished run.')
        self._browser_button.setToolTip(self.browser_button_tooltip)
        self._browser_button.clicked.connect(lambda checked=False: self.view_in_browser_requested.emit())
        self._browser_button.hide()
        self._plot_area.resized.connect(self._place_plot)
        self._view_box.sigResized.connect(lambda _view_box: self._place_plot())

        self._mouse_proxy = pg.SignalProxy(self._graphics.scene().sigMouseMoved, rateLimit=30,
                                           slot=self._on_mouse_moved)
        for keys, slot in (('Return', self._finish_polygon), ('Enter', self._finish_polygon),
                           ('Esc', self._on_escape)):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(keys), self)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)

        document.replaced.connect(self._on_document_replaced)
        document.changed.connect(self._on_document_changed)
        document.node_selected.connect(self._on_node_selected)
        document.geometry_group_changed.connect(lambda _names: self._schedule_refresh(selection_only=True))
        document.issues_invalidated.connect(self._update_sweep_status)   # budgets / built counts move the memory line
        self._model = self._evaluate()
        self._schedule_refresh()

    # ---- public API ----
    @property
    def tool(self):
        return self._tool

    def set_hover_entities(self, entities, fill_domains=False):
        """Highlight `entities` dashed beside the selection (a hovered settings selection entry; [] clears it)."""
        request = (list(entities), bool(fill_domains))
        if request != self._hover_request:
            self._hover_request = request
            self._redraw_hover()

    def set_hover_node(self, node):
        """Hover highlight of what selecting `node` would highlight (a hovered model tree node; None clears it)."""
        self.set_hover_entities(*(self._highlight_request(node) if node else ([], False)))

    @property
    def current_field(self):
        """FieldData shown in the field view (None before the first show_field)."""
        return self._current_field

    def set_tool(self, tool):
        """Activate a tool (TOOLS); 'profile' needs a field and switches to the field view, a draw tool to the geometry
        view. tool_changed fires when
        the tool changes or a request is refused (so tool actions resync)."""
        if tool not in TOOLS:
            raise ValueError(f'unknown canvas tool {tool!r}; valid: {", ".join(TOOLS)}')
        requested = tool
        self._cancel_drawing()
        if tool == 'profile' and self._current_field is None:
            self._set_edit_message('The line profile needs a field: show a result first.')
            tool = 'select'
        if tool != 'profile':
            self._remove_profile_roi()
        changed = tool != self._tool or tool != requested
        self._tool = tool
        cursor = QtCore.Qt.CursorShape.CrossCursor if tool in _DRAG_TOOLS or tool in ('polygon', 'point') \
            else QtCore.Qt.CursorShape.ArrowCursor
        self._graphics.viewport().setCursor(cursor)
        if tool == 'profile':
            if self.mode != 'field':
                self.show_field()
            self._ensure_profile_roi()
        elif tool != 'select' and self.mode != 'geometry':   # drawing happens in the geometry view
            self._set_mode('geometry')
        if changed:
            self.tool_changed.emit(tool)

    def show_geometry(self):
        self._set_mode('geometry')

    def show_mesh(self):
        self._set_mode('mesh')

    def show_field(self, field_data=None, color_range=None):
        """Show field_data (a CPU FieldData) in the field view; None re-shows the current field. color_range (e.g.
        [min, max] over every replay frame) fixes the colour limits for this field_data."""
        if field_data is not None:
            values, extent, self._native = _display_grid(field_data)
            self._display = (values, extent)
            self._current_field = field_data
            self._color_range = None if color_range is None else np.asarray(color_range)
        if self._current_field is None:
            self._set_edit_message('No field to show yet: build / compute, then pick a field in the Results panel.')
            return
        if (self.mode != 'field' or not self._field_image.isVisible() or self._outlines_dark != self._dark_field()
                or self._view_is_stale()):
            self._set_mode('field')      # full redraw: image visibility, colour bar, outline colour, cut view
        else:
            self._update_field_image()
        if self._profile_roi is not None:
            self._emit_profile()

    def set_colormap(self, name):
        """Colormap override (matplotlib name) for fields; None or '' restores each field's own colormap."""
        if name:
            self._colormap(name)
        self._colormap_name = name or None
        if self.mode == 'field':
            self._redraw()

    def set_symmetric(self, flag):
        """Symmetric colour limits about 0 (bool); None restores each field's FieldInfo.signed."""
        self._symmetric = None if flag is None else bool(flag)
        if self.mode == 'field':
            self._update_field_image()

    def set_show_field_mesh(self, flag):
        """Draw the cell lines of the shown field's own mesh over it (field view; triangles: the built mesh)."""
        self._show_field_mesh = bool(flag)
        if self.mode == 'field':
            self._redraw()

    def set_results_meshes(self, estimates, level_text=''):
        """Meshes the results were computed on where they are not the model's (mesh refinement: {mesh name: estimate}
        of the last level) and the level text naming them in the field title / badge; ({}, '') = the model's."""
        if not estimates and not self._results_meshes and level_text == self._results_level_text:
            return   # nothing to change (estimates hold arrays: never compared)
        self._results_meshes = dict(estimates)
        self._results_level_text = level_text
        if self.mode == 'field':
            self._redraw()

    def set_sweep_value(self, parameter=None, value=None):
        """Show the model at a running sweep's value (`parameter` at `value`; the sliders follow it, disabled); None =
        the run ended: back to the sliders' choice."""
        running = None if parameter is None else (parameter, float(value))
        if running != self._running_sweep_value:
            self._running_sweep_value = running
            self._update_sweep_labels()
            self._schedule_refresh()

    def set_results_sweep_value(self, parameter=None, value=None):
        """Evaluate the field view's geometry with `parameter` at the sweep value of the shown results (a finished
        sweep); a running sweep's value (set_sweep_value) wins; None = the document's parameters."""
        sweep_value = None if parameter is None else (parameter, float(value))
        if sweep_value != self._results_sweep_value:
            self._results_sweep_value = sweep_value
            if self.mode == 'field':
                self._schedule_refresh()

    def set_mesh_store(self, store):
        """Source of the elements drawn in the mesh view and by 'Show mesh' (mesh_preview.ElementMeshStore)."""
        self._mesh_store = store
        store.changed.connect(self._on_mesh_store_changed)

    def _on_mesh_store_changed(self, mesh_name):
        if mesh_name == self._model.mesh_name:
            self._update_sweep_status()
            if self.mode != 'geometry':
                self._schedule_refresh()

    # ---- document signals ----
    def _on_document_replaced(self):
        """New / opened model: drop the old model's field, view fit and shape in progress (changed('all') redraws)."""
        self._current_field = None
        self._display = None
        self._native = None
        self._detail_image.hide()
        self._color_range = None
        self._view_key = None
        self._running_sweep_value = None
        self._results_sweep_value = None
        self._sweep_choice = {}
        self._cancel_drawing()
        if self._tool == 'profile':
            self.set_tool('select')
        self._remove_profile_roi()
        self._node_view = None               # the document selects ('model',) without node_selected
        if self.mode == 'field':
            self.mode = 'geometry'
        self._update_browser_button()
        self._view, self._last_side_view, self._cuts = 'xy', None, {}

    def _on_document_changed(self, section, origin):
        self._edit_message = ''
        if section in ('model', 'results') and self._model.revision == self._document.revision - 1:
            # title / description / result settings: shapes, preview and mesh still hold; only the selection overlays
            # (a derived value's selection) and the title follow the edit
            self._model.revision = self._document.revision
            if self.mode == 'geometry' and self._model.size_x is not None:
                self._plot.setTitle(self._geometry_title(self._model))
            self._schedule_refresh(selection_only=True)
            return
        self._schedule_refresh()

    def _on_node_selected(self, node_path):
        """The Mesh / Results node switches to the mesh / field view (Results without a field: the field shown later);
        another node then shows the geometry view unless the view was changed in between."""
        view = node_view(node_path)
        if view is not None:
            switch = self.mode != view and (view != 'field' or self._current_field is not None)
            if switch:
                self._set_mode(view, deferred=True)
            self._node_view = view
            if switch:
                return
        elif self._node_view is not None:
            self._set_mode('geometry', deferred=True)
            return
        self._schedule_refresh(selection_only=True)

    def _schedule_refresh(self, selection_only=False):
        if not selection_only:
            self._full_redraw_needed = True
        if not self._refresh_pending:
            self._refresh_pending = True
            QtCore.QTimer.singleShot(0, self._refresh)

    def _refresh(self):
        self._refresh_pending = False
        if self._model.revision != self._document.revision or self._view_is_stale():
            self._model = self._evaluate()
            self._full_redraw_needed = True
        if self._full_redraw_needed:
            self._redraw()
        else:
            self._redraw_selection()

    def _active_mesh_name(self):
        """Mesh the canvas shows: the shown field's in the field view; else the selected mesh node's, the selected
        physics / feature's or a selected coupling's target mesh; else the default mesh (None without meshes)."""
        spec = self._document.spec
        if self.mode == 'field' and self._current_field is not None:
            name = field_mesh_name(self._current_field, spec)
            if any(mesh_spec.name == name for mesh_spec in spec.meshes):
                return name
        return mesh_of_node(spec, self._document.current_node) or self._document.default_mesh_name()

    def _view_is_stale(self):
        """True when the model was evaluated for another mesh, sweep value or view than shown now
        (canvas_model.view_is_stale)."""
        return view_is_stale(self._model, self.mode, self._view, self._active_mesh_name(), self._shown_sweep_value(),
                             self._current_field)

    def _shown_axes(self, model):
        """Scene (u, v) axis names (canvas_model.shown_axes)."""
        from ..app_state.canvas_model import shown_axes
        return shown_axes(model, self.mode, self._current_field)

    def _set_mode(self, mode, deferred=False):
        """Switch view; a switch to another view than the Mesh / Results node chose ends that node's auto switch.
        deferred: redraw via the timer."""
        if mode != self._node_view:
            self._node_view = None
        if mode != 'field':
            self._remove_profile_roi()
            if self._tool == 'profile':
                self.set_tool('select')
        if mode != 'geometry' and self._tool not in ('select', 'profile'):   # draw tools belong to the geometry view
            self.set_tool('select')
        self.mode = mode
        self._update_browser_button()
        if deferred:
            self._schedule_refresh()
        else:
            if self._view_is_stale():
                self._model = self._evaluate()
            self._redraw()

    def _update_browser_button(self):
        """View in browser shown in the field view with a field, at the plot frame's top-right corner."""
        shown = self.mode == 'field' and self._current_field is not None
        self._browser_button.setVisible(shown)
        if shown:
            frame = self._graphics.geometry()
            hint = self._browser_button.sizeHint()
            self._browser_button.setGeometry(max(frame.right() - hint.width() - 4, frame.left()), frame.top() + 2,
                                             hint.width(), hint.height())
            self._browser_button.raise_()

    def _set_edit_message(self, text):
        self._edit_message = text
        self._update_banner()

    def _report_refused_edit(self, text):
        """A refused document edit: the banner, plus edit_refused (status bar and Messages tab, as the other panels)."""
        self._set_edit_message(text)
        self.edit_refused.emit(text)

    # ---- evaluation (CPU) ----
    def _evaluate(self):
        """Evaluate the document's geometry, mesh estimate and material preview at the shown sweep values
        (_shown_sweep_value) in the shown view (canvas_model.evaluate); problems go to the banner; then the layer
        selector."""
        self._sync_sweep_controls()
        sweep_value = self._shown_sweep_value()
        inputs = evaluation_inputs(self._document, self._active_mesh_name(), sweep_value, self._value_estimates())
        model = evaluate(inputs, self.mode, self._view, self._layer, self._cuts, self._current_field,
                         None if self._display is None else self._display[1])
        if model.size_z is None:
            self._view = 'xy'
        if not model.field_cut:   # the field's layer is shown, the edited one kept
            self._layer = model.layer
        self._sync_layer_combo(model)
        return model

    def _sync_view_row(self, model):
        """3D view row: View combo and cut position (the field's cut in the field view), the Layer combo in the top
        view (a field's z cut: its height instead), the cut position and Stretch z in side views (signals blocked);
        hidden in 2D."""
        self._view_row.setVisible(model.size_z is not None)
        if model.size_z is None:
            return
        axis = spin_axis(model, self.mode)
        self._view_combo.blockSignals(True)
        self._view_combo.setCurrentIndex([view for view, _ in _VIEWS].index(model.view))
        self._view_combo.blockSignals(False)
        for widget in (self._layer_label, self._layer_combo):
            widget.setVisible(axis is None)
        for widget in (self._cut_label, self._cut_spin):
            widget.setVisible(axis is not None)
        self._stretch_check.setVisible(model.view != 'xy')
        if axis is None:
            return
        self._cut_label.setText(f'at {axis} =')
        self._cut_spin.blockSignals(True)
        try:
            self._cut_spin.setSuffix(f' {model.unit}')
            self._cut_spin.setRange(0.0, model.axis_size(axis) / model.scale)
            self._cut_spin.setSingleStep(2.0 * cut_tolerance(model, axis) / model.scale)
            self._cut_spin.setValue(model.cut / model.scale)
        finally:
            self._cut_spin.blockSignals(False)

    def _on_view_changed(self, index):
        """Top / Front / Side chosen: re-evaluate outlines, hidden objects and the preview for that view (side views
        return to the select tool: they do not draw). Field view: request that view's cut from the Results panel."""
        self._view = self._view_combo.itemData(index)
        if self._view != 'xy':
            self._last_side_view = self._view
            if self._tool not in ('select', 'profile'):
                self.set_tool('select')
        if self.mode == 'field':
            cut_axis = _VIEW_CUT_AXIS.get(self._view)
            self._request_field_cut('z' if cut_axis is None else cut_axis,
                                    None if cut_axis is None else cut_position(self._model, cut_axis, self._cuts))
            return
        self._cancel_drawing()
        self._model = self._evaluate()
        self._redraw()

    def _on_cut_changed(self, value):
        """Cut position edited (scene units): re-evaluate the side view there (field view: request that cut)."""
        axis = spin_axis(self._model, self.mode)
        if axis is None:
            return
        self._cuts[axis] = float(value) * self._model.scale
        if self.mode == 'field':
            self._request_field_cut(axis, self._cuts[axis])
            return
        self._model = self._evaluate()
        self._redraw()

    def _request_field_cut(self, axis, position):
        """Field view: ask the Results panel for the cut (axis, position [m] or None); the row shows the shown field's
        cut until the fetched field replaces it."""
        self._sync_view_row(self._model)
        self.field_cut_requested.emit(axis, position)

    def _on_cut_line_moved(self, axis, line):
        """The top view's dashed cut line was dragged: the side view of that axis cuts there next."""
        self._cuts[axis] = float(line.value()) * self._model.scale

    def _on_stretch_toggled(self, checked):
        self._stretch_z = bool(checked)
        self._redraw()

    def _pick_layer(self, z):
        """Side views: make the layer slab holding height z [m] the Top view's layer (shaded here)."""
        model = self._model
        layer = picked_layer(model, z)
        if layer is None:
            return
        self._layer = model.layer = layer
        self._sync_layer_combo(model)
        self._redraw()

    def _sync_layer_combo(self, model):
        """Layer selector entries: 'All layers' + one per layer slab (canvas_model.layer_choices; signals blocked)."""
        self._layer_combo.blockSignals(True)
        try:
            self._layer_combo.clear()
            for label, layer in layer_choices(model):
                self._layer_combo.addItem(label, layer)
            index = model.layers.index(model.layer) + 1 if model.layer is not None else 0
            self._layer_combo.setCurrentIndex(index)
        finally:
            self._layer_combo.blockSignals(False)

    def _on_layer_changed(self, index):
        """Show / edit another layer: re-evaluate the outlines, hidden objects and the material preview."""
        layer = self._layer_combo.itemData(index)
        self._layer = tuple(layer) if layer is not None else None
        self._cancel_drawing()
        self._model = self._evaluate()
        self._full_redraw_needed = True
        self._redraw()

    # ---- drawing ----
    def _redraw(self):
        """Rebuild every overlay for the current mode (deferred; called from _refresh / mode changes), then the
        figure style of plot_panel."""
        self._draw_view()
        self._update_sweep_status()
        self.plot_panel.apply()

    def _draw_view(self):
        model = self._model
        self._full_redraw_needed = False
        self._clear_overlay()
        self._update_banner()
        self._outlines_dark = self.mode == 'field' and self._dark_field()
        legend = []
        valid = model.size_x is not None
        self._material_image.setVisible(valid and self.mode == 'geometry' and model.preview is not None)
        field_visible = self.mode == 'field' and self._current_field is not None
        self._field_image.setVisible(field_visible)
        if not field_visible:
            self._detail_image.hide()
        self._set_colorbar_visible(field_visible)
        self._highlight_image.hide()
        self._hover_image.hide()
        self._sync_view_row(model)
        u_axis, v_axis = self._shown_axes(model)
        stretched = model.view != 'xy' and self._stretch_z
        self._plot.setLabel('bottom', f'{u_axis} ({model.unit})')
        self._plot.setLabel('left', f'{v_axis} ({model.unit}, stretched)' if stretched else f'{v_axis} ({model.unit})')
        self.plot_panel.set_unit_length(model.scale)   # the scale bar shown instead of the axes names lengths with it
        self._update_mesh_badge(model)
        if self.mode == 'field':
            self._update_field_image()
            legend.append(html.escape(canvas_texts.FIELD_VIEW_HINT))
        self._base_legend = legend
        if not valid:
            self._remove_roi()
            if self.mode != 'field':
                self._plot.setTitle('')
            self._set_legend(legend)
            return
        if self.mode == 'geometry':
            self._plot.setTitle(self._geometry_title(model))
            legend.extend(self._draw_materials(model))
            legend.extend(self._draw_pml(model))
            self._draw_face_labels(model)
            self._draw_feature_glyphs(model)
        elif self.mode == 'mesh':
            self._plot.setTitle(html.escape(canvas_texts.mesh_title(self._document.spec, model)))
            legend.extend(self._draw_mesh(model))
        elif (self.mode == 'field' and self._show_field_mesh and self._current_field is not None
              and self._shown_axes(model) == model.scene_axes):
            legend.extend(self._draw_field_mesh(model))
        if self.mode != 'field' and model.size_z is not None:
            legend.append(self._draw_view_links(model))
        if self._shown_axes(model) != model.scene_axes:   # a 3D side cut of an earlier build on a now-2D model
            legend.append(html.escape(canvas_texts.SIDE_CUT_LEGEND))
            self._set_legend(legend)
            self._reset_view_if_needed(model)
            return
        self._draw_domain_outline(model)
        self._draw_object_outlines(model)
        self._draw_selection(model)
        self._draw_hover(model)
        self._reset_view_if_needed(model)

    def _draw_view_links(self, model):
        """3D cross-links: the top view's dashed, draggable line of the last side view's cut; a side view's shaded
        Top-view layer. Returns the legend line."""
        if model.view == 'xy':
            if self._last_side_view is None:
                return ''
            axis = _VIEW_CUT_AXIS[self._last_side_view]
            size_axis = model.size_x if axis == 'x' else model.size_y
            line = pg.InfiniteLine(pos=cut_position(model, axis, self._cuts) / model.scale, angle=90 if axis == 'x' else 0,
                                   movable=True, bounds=(0.0, size_axis / model.scale),
                                   pen=pg.mkPen(_CUT_LINE_COLOR, width=2, style=QtCore.Qt.PenStyle.DashLine),
                                   hoverPen=pg.mkPen(_CUT_LINE_COLOR, width=3))
            line.sigPositionChangeFinished.connect(lambda moved, axis=axis: self._on_cut_line_moved(axis, moved))
            self._add_overlay(line, 13)
            return html.escape(canvas_texts.view_links_text(model, self._last_side_view))
        if model.layer is not None:
            item = QtWidgets.QGraphicsRectItem(self._scene_rect((0.0, model.plane_size()[0], *model.layer)))
            item.setPen(pg.mkPen(None))
            item.setBrush(pg.mkBrush(*_LAYER_SHADE_RGBA))
            self._add_overlay(item, -6)
        return html.escape(canvas_texts.view_links_text(model, self._last_side_view))

    def _geometry_title(self, model):
        return html.escape(canvas_texts.geometry_title(self._document.spec, model))

    def _redraw_selection(self):
        """Redraw only the selection-dependent items (highlight, ROI, legend hint) at an unchanged revision and mode."""
        self._clear_overlay(self._highlight_items)
        self._highlight_image.hide()
        self._update_mesh_badge(self._model)   # a selected coupling names its mesh transfer
        if self._model.size_x is not None and self._shown_axes(self._model) == self._model.scene_axes:
            self._draw_selection(self._model)

    def _redraw_hover(self):
        """Redraw only the hover highlight (a hovered settings entry / tree node changed)."""
        self._clear_overlay(self._hover_items)
        self._hover_image.hide()
        if self._model.revision != self._document.revision:   # the pending full redraw draws it
            return
        if self._model.size_x is not None and self._shown_axes(self._model) == self._model.scene_axes:
            self._draw_hover(self._model)

    def _draw_selection(self, model):
        self._draw_highlight(model)
        self._sync_roi(model)
        hint = [html.escape(self._roi_hint)] if self._roi_hint else []
        self._set_legend(self._base_legend + hint)

    def _set_legend(self, parts):
        self._legend.setText('<br>'.join(part for part in parts if part))
        self._legend.setVisible(any(parts))

    def _update_mesh_badge(self, model):
        """Badge naming the active mesh in its colour (canvas_texts.mesh_badge)."""
        adapted = self._results_meshes.get(model.mesh_name)
        badge = canvas_texts.mesh_badge(self._document.spec, self._registry, model, self.mode,
                                        self._document.current_node, adapted, self._results_level_text)
        if badge is None:
            self._mesh_badge.hide()
            return
        self._mesh_badge.setStyleSheet(f'QLabel {{ border-left: 4px solid {badge["color"]}; padding: 2px 4px; }}')
        self._mesh_badge.setText('<br>'.join(badge['html']))
        self._mesh_badge.show()

    def _update_banner(self):
        lines = canvas_texts.banner_lines(self._edit_message, self._model.problems if self._model is not None else [])
        self._banner.setText('\n'.join(lines))
        self._banner.setVisible(bool(lines))

    def _clear_overlay(self, items=None):
        """Remove the given overlay list (None: every overlay, highlights and hover included) from the plot."""
        lists = [self._overlay_items, self._highlight_items, self._hover_items] if items is None else [items]
        for item_list in lists:
            for item in item_list:
                self._plot.removeItem(item)
            item_list.clear()

    def _add_overlay(self, item, z_value, items=None):
        """Add item to the plot and to `items` (None: the general overlay list)."""
        item.setZValue(z_value)
        self._plot.addItem(item, ignoreBounds=True)
        (self._overlay_items if items is None else items).append(item)
        return item

    def _scene_rect(self, extent):
        """QRectF in scene units of an (x0, x1, y0, y1) extent [m]."""
        x0, x1, y0, y1 = (value / self._model.scale for value in extent)
        return QtCore.QRectF(x0, y0, x1 - x0, y1 - y0)

    def _polyline_item(self, polylines, pen):
        """One PlotCurveItem drawing (N, 2) polylines [m] (NaN-separated, scene units)."""
        inverse_scale = 1.0 / self._model.scale
        xs, ys = [], []
        for polyline in polylines:
            polyline = np.asarray(polyline, dtype=np.float64)
            xs.extend((polyline[:, 0] * inverse_scale, [np.nan]))
            ys.extend((polyline[:, 1] * inverse_scale, [np.nan]))
        return pg.PlotCurveItem(x=np.concatenate(xs), y=np.concatenate(ys), pen=pen, connect='finite')

    def _text_item(self, text, color, position, anchor, angle=0):
        item = pg.TextItem(text, color=color, anchor=anchor, angle=angle, fill=pg.mkBrush(255, 255, 255, 170))
        item.setPos(position[0] / self._model.scale, position[1] / self._model.scale)
        return item

    def _colormap(self, name):
        """Cached pyqtgraph ColorMap of a matplotlib colormap name; ValueError for unknown names."""
        if name not in self._colormaps:
            try:
                colormap = pg.colormap.get(name, source='matplotlib')
            except (ValueError, KeyError, AttributeError) as exc:
                raise ValueError(f'unknown colormap {name!r}: {exc}') from None
            if colormap is None:   # pyqtgraph returns None when matplotlib cannot be imported
                raise ValueError(f'colormap {name!r} needs matplotlib, which could not be imported')
            self._colormaps[name] = colormap
        return self._colormaps[name]

    def _set_colorbar_visible(self, visible):
        self._colorbar.setOpacity(1.0 if visible else 0.0)

    def _align_colorbar(self, *_):
        """Colour bar margins so its bar spans exactly the view box (not the title row / bottom axis beside it)."""
        view_rect = self._view_box.sceneBoundingRect()
        bar_rect = self._colorbar.vb.sceneBoundingRect()
        if view_rect.height() <= 1 or bar_rect.height() <= 1:
            return
        left, top, right, bottom = self._colorbar.layout.getContentsMargins()
        aligned_top = max(top + view_rect.top() - bar_rect.top(), 0.0)
        aligned_bottom = max(bottom + bar_rect.bottom() - view_rect.bottom(), 0.0)
        if abs(aligned_top - top) > 0.5 or abs(aligned_bottom - bottom) > 0.5:   # converges: no resize loop
            self._colorbar.layout.setContentsMargins(left, aligned_top, right, aligned_bottom)

    def _draw_materials(self, model):
        """Categorical material image; returns legend lines (rich text)."""
        legend = canvas_texts.materials_legend(model.preview)
        if legend is None:
            return []
        index_image, names, extent = model.preview
        lut = np.zeros((len(names) + 1, 4), dtype=np.uint8)
        lut[0] = (255, 255, 255, 0)
        for index in range(len(names)):
            lut[index + 1] = _rgba(_material_color(index))
        self._material_image.setImage(lut[index_image], autoLevels=False, levels=(0, 255),
                                      rect=self._scene_rect(extent))
        return [canvas_texts.materials_legend_html(legend)]

    def _draw_pml(self, model):
        """Grey absorbing ring / shell of the shown plane from the mesh estimate (canvas_model.absorbing_layer);
        returns legend lines."""
        rings, kind = absorbing_layer(model)
        for ring in rings:
            item = QtWidgets.QGraphicsRectItem(self._scene_rect(ring))
            item.setPen(pg.mkPen(None))
            item.setBrush(pg.mkBrush(110, 110, 110, 55))
            self._add_overlay(item, -5)
        text = canvas_texts.absorbing_text(model, kind)
        return [html.escape(text)] if text else []

    def _draw_tetrahedron_mesh(self, model):
        """Tetrahedron mesh view: the built mesh (else a preview of the same inputs; the mesh view asks for one itself
        up to AUTO_PREVIEW_MAX_TETRAHEDRA) cut by the shown plane; without either the estimate. Legend lines."""
        drawing = self._element_drawing(model)
        if drawing is not None:
            return self._draw_tetrahedron_cut(model, drawing)
        return self._element_estimate_lines(model)

    def _element_drawing(self, model):
        """The mesh store's drawing of the model's element mesh at the shown sweep values (None: none)."""
        store = self._mesh_store
        return store.drawing(model.mesh_name, self._value_estimates()) if store is not None else None

    def _element_estimate_lines(self, model):
        """Legend lines of an element mesh not drawn yet: its estimate and the meshing status."""
        store = self._mesh_store.store if self._mesh_store is not None else None
        return _plain_html([canvas_texts.element_estimate_text(model.mesh),
                            canvas_texts.element_mesh_status(store, model.mesh_name, self._value_estimates(),
                                                             self.mode, model.mesh.kind)])

    def _draw_tetrahedron_cut(self, model, drawing):
        """Outlines of the tetrahedra's cross-sections with the shown plane (PML shell ones fainter) and the dashed
        window outline; legend lines."""
        axis, position = tetrahedron_cut_plane(model, self.mode, self._current_field)
        segments, shell_segments = self._tetrahedron_cut_cache.cut(drawing.lines, axis, position, model.scene_axes)
        self._draw_element_edges(model, drawing, ((shell_segments, 45), (segments, 90)))
        return _plain_html(canvas_texts.tetrahedron_cut_texts(drawing, axis, position))

    def _face_texts(self):
        """{face: ['physics: condition', ...]} of the outer faces (canvas_scene.face_texts)."""
        return face_texts(self._document.spec, self._registry)

    def _draw_face_labels(self, model):
        """Labels of the shown plane's four outer faces (side views: z_lo / z_hi below / above)."""
        faces = model.plane_faces
        face_segments = model.face_segments()
        # (lo u, hi u, lo v, hi v) edge -> (anchor, angle): text at the face midpoint, just inside the face (a polar
        # sector: centred on the middle of its arc / ray, unrotated)
        placements = (dict.fromkeys(faces, ((0.5, 0.5), 0)) if model.domain_map is not None else
                      dict(zip(faces, (((0.5, 0.0), 90), ((0.5, 1.0), 90), ((0.5, 1.0), 0), ((0.5, 0.0), 0)))))
        face_texts = self._face_texts()
        for face in faces:
            texts = face_texts.get(face)
            if texts and face in face_segments:   # wrapped polar rays are no faces
                anchor, angle = placements[face]
                segment = face_segments[face]
                position = segment.mean(axis=0) if len(segment) == 2 else segment[len(segment) // 2]
                self._add_overlay(self._text_item(' | '.join(texts), _FACE_LABEL_COLOR, position, anchor, angle), 12)

    def _draw_feature_glyphs(self, model):
        spec = self._document.spec
        for physics, physics_type in known_physics(spec, self._registry):
            for feature, feature_type, entities in _enabled_features(spec, physics, physics_type):
                color = glyph_color(feature_type)
                feature_type = self._channel_glyph_type(physics, feature, feature_type)
                for entity in entities:
                    shape = model.shapes.get(entity)
                    if shape is None or entity in model.hidden:   # 3D: only objects in the shown layer / cut
                        continue
                    if model.view == 'xy':
                        self._draw_glyph(model, feature_type, shape, color, feature.name)
                    else:
                        self._draw_section_glyph(model, feature_type, shape, color, feature.name)

    def _channel_glyph_type(self, physics, feature, feature_type):
        return channel_glyph_type(self._registry, physics, feature, feature_type)

    def _draw_section_glyph(self, model, feature_type, shape, color, label):
        """Side views: glyph of one feature on the object's section (points and line crossings as markers, lines in
        the cut as segments; no cell snapping)."""
        curves, markers = _split_markers(model.outlines.get(shape.name, []))
        entity_kind = GEOMETRY_KINDS[shape.kind].entity_kind
        if markers:
            marker_scene = np.asarray(markers) / model.scale
            self._add_overlay(_PassiveScatter(x=marker_scene[:, 0], y=marker_scene[:, 1], size=14,
                                              symbol=_PG_SYMBOLS[glyph_symbol(feature_type)],
                                              brush=pg.mkBrush(color), pen=pg.mkPen('w', width=1)), 10)
        if curves:
            solid = entity_kind == 'line' and feature_type.category == 'monitor'
            style = QtCore.Qt.PenStyle.SolidLine if solid else QtCore.Qt.PenStyle.DashLine
            pen = pg.mkPen(color, width=3 if entity_kind == 'line' else 2, style=style)
            self._add_overlay(self._polyline_item(curves, pen), 10)
        if entity_kind == 'domain':
            u0, _, _, v1 = model.plane_box(shape.name)
            anchor_point = (u0, v1)
        elif curves or markers:
            anchor_point = tuple(curves[0][0]) if curves else tuple(markers[0])
        else:
            return
        self._add_overlay(self._text_item(label, color, anchor_point, (0.0, 1.0)), 11)

    def _draw_glyph(self, model, feature_type, shape, color, label):
        """Glyph of one feature on one object, on the cells the solver uses (canvas_scene.glyph_geometry)."""
        glyph = glyph_geometry(model, feature_type, shape)
        if glyph['points']:
            points = np.asarray(glyph['points']) / model.scale
            item = _PassiveScatter(x=points[:, 0], y=points[:, 1], size=14,
                                   symbol=_PG_SYMBOLS[glyph_symbol(feature_type)],
                                   brush=pg.mkBrush(color), pen=pg.mkPen('w', width=1))
            self._add_overlay(item, 10)
        if glyph['polylines']:
            pen = pg.mkPen(color, width=glyph['width'], style=_GLYPH_PEN_STYLES[glyph['style']])
            self._add_overlay(self._polyline_item(glyph['polylines'], pen), 10)
        self._add_overlay(self._text_item(label, color, glyph['anchor'], (0.0, 1.0)), 11)

    def _draw_domain_outline(self, model):
        if model.domain_map is not None and model.domain_map.wrapped_faces():
            domain = list(model.face_segments().values())   # the arcs only: the joined rays are no boundary
        elif model.domain_map is not None:
            domain = [model.domain_map.outline()]
        else:
            size_u, size_v = model.plane_size()
            domain = [np.array([[0.0, 0.0], [size_u, 0.0], [size_u, size_v], [0.0, size_v], [0.0, 0.0]])]
        self._add_overlay(self._polyline_item(domain, pg.mkPen('k', width=1.5)), 4)

    def _draw_object_outlines(self, model):
        """Non-interactive outlines of every object (consumed composite inputs dashed, composites labelled); one-vertex
        outlines (points, side-view line crossings) as markers."""
        main_color = (255, 255, 255, 210) if self._outlines_dark else (40, 40, 40, 220)
        main, consumed, points = [], [], []
        for name, polylines in model.outlines.items():   # empty: hidden, or a 3D object off the shown layer / cut
            kind = model.shapes[name].kind
            curves, markers = _split_markers(polylines)
            points.extend(markers)
            (consumed if name in model.consumed else main).extend(curves)
            if GEOMETRY_KINDS[kind].composite and self.mode == 'geometry' and name not in model.hidden:
                u0, v0, u1, v1 = model.plane_box(name)
                self._add_overlay(self._text_item(name, '#404040', (0.5 * (u0 + u1), 0.5 * (v0 + v1)),
                                                  (0.5, 0.5)), 6)
        if main:
            self._add_overlay(self._polyline_item(main, pg.mkPen(main_color, width=1.5)), 5)
        if consumed:
            pen = pg.mkPen(main_color[:3] + (130,), width=1, style=QtCore.Qt.PenStyle.DashLine)
            self._add_overlay(self._polyline_item(consumed, pen), 5)
        if points:
            points = np.asarray(points) / model.scale
            self._add_overlay(_PassiveScatter(x=points[:, 0], y=points[:, 1], symbol='+', size=11,
                                              pen=pg.mkPen(main_color, width=1.5)), 5)

    def _dark_field(self):
        """True when the shown field's colormap (override or FieldInfo.cmap) is dark."""
        return dark_field(self._current_field, self._colormap_name)

    def _highlight_request(self, node=None):
        """(entities, fill domain objects) of `node` (canvas_scene.highlight_request; also preview_3d's)."""
        return highlight_request(self._document, node)

    def _draw_highlight(self, model):
        """Highlight the current node's selection: faces, outlines, points and a translucent domain fill."""
        entities, fill_domains = self._highlight_request()
        if not entities:
            return
        interface = self._highlight_interface(entities)
        if interface is not None and model.view == 'xy' and model.size_z is None:
            self._draw_interface_highlight(model, interface)
            return
        self._draw_entities(model, entities, fill_domains, pg.mkPen(HIGHLIGHT_COLOR, width=4), self._highlight_items,
                            self._highlight_image, HIGHLIGHT_COLOR)

    def _draw_hover(self, model):
        """Hover highlight of a settings / tree entry (`set_hover_entities`): dashed, its own items and fill image."""
        entities, fill_domains = self._hover_request
        if entities:
            self._draw_entities(model, entities, fill_domains,
                                pg.mkPen(_HOVER_COLOR, width=3, style=QtCore.Qt.PenStyle.DashLine),
                                self._hover_items, self._hover_image, _HOVER_COLOR)

    def _draw_entities(self, model, entities, fill_domains, pen, items, image, fill_color):
        """Faces, outlines, points (circled) and, with fill_domains, a translucent fill of the entities (named
        selections expanded) into the overlay list `items` and the mask ImageItem `image`."""
        try:
            expanded = expand_entities(self._document.spec, entities)
        except (ValueError, TypeError):
            return
        face_segments = model.face_segments()
        polylines, points, mask = [], [], None
        for entity in expanded:
            if entity in face_segments:
                polylines.append(face_segments[entity])
                continue
            if entity == 'all':
                if model.preview is not None and model.domain_map is not None:   # the sector's pixels
                    pixel_u, pixel_v = preview_pixel_centers(model.preview[2], model.preview[0].shape)
                    mask = model.domain_map.contains(pixel_u[:, None], pixel_v[None, :])
                elif model.preview is not None:
                    mask = np.ones(model.preview[0].shape, dtype=bool)
                continue
            shape = model.shapes.get(entity)
            if shape is None or entity in model.hidden:   # 3D: absent from the shown layer, as outlines and hits
                continue
            entity_kind = GEOMETRY_KINDS[shape.kind].entity_kind
            if entity_kind == 'point' and model.view == 'xy':   # on the object's own marker (its stored x, y)
                points.append((shape.values['x'], shape.values['y']))
                continue
            curves, markers = _split_markers(model.outlines.get(entity, []))
            polylines.extend(curves)
            points.extend(markers)
            if entity_kind == 'domain' and fill_domains:
                object_mask = model.preview_mask(entity)
                if object_mask is not None:
                    mask = object_mask.copy() if mask is None else (mask | object_mask)
        if polylines:
            self._add_overlay(self._polyline_item(polylines, pen), 15, items)
        if points:
            points = np.asarray(points) / model.scale
            self._add_overlay(_PassiveScatter(x=points[:, 0], y=points[:, 1], symbol='o', size=22,
                                              brush=pg.mkBrush(None), pen=pg.mkPen(fill_color, width=3)), 15, items)
        self._show_highlight_mask(model, mask, image, fill_color)

    def _show_highlight_mask(self, model, mask, image=None, color=HIGHLIGHT_COLOR):
        """Translucent fill of a bool mask on the material-preview grid into `image` (None: the selection highlight
        image; mask None / empty: nothing)."""
        image = self._highlight_image if image is None else image
        if mask is not None and mask.any():
            rgba = np.zeros(mask.shape + (4,), dtype=np.uint8)
            rgba[mask] = _rgba(color, 80)
            image.setImage(rgba, autoLevels=False, levels=(0, 255), rect=self._scene_rect(model.preview[2]))
            image.show()

    def _highlight_interface(self, entities):
        """The 'interface' SelectionSpec the current node highlights (the selection itself, or a derived value over
        exactly one), else None."""
        node = self._document.current_node
        spec = self._document.spec
        if node and node[0] == 'selection' and len(node) == 2:
            selection = next((item for item in spec.selections if item.name == node[1]), None)
            return selection if selection is not None and selection.kind == 'interface' else None
        return interface_selection(spec, entities)

    def _draw_interface_highlight(self, model, selection):
        """An interface selection as interface sampling reads it: its objects' outlines (composites: the result's
        boundary; window-edge parts skipped) and a translucent band on the side it reads."""
        try:
            objects = interface_objects(self._document.spec, selection)
        except (ValueError, TypeError):
            return
        u0, u1, v0, v1 = model.plane_extent()
        spacing = max(u1 - u0, v1 - v0) / _INTERFACE_OUTLINE_SAMPLES
        if model.domain_map is not None:
            def inside(points):
                return np.asarray(model.domain_map.contains(points[:, 0], points[:, 1]), dtype=bool)
        else:
            def inside(points):
                return (points[:, 0] > u0) & (points[:, 0] < u1) & (points[:, 1] > v0) & (points[:, 1] < v1)
        segments, band = [], None
        for name in objects:
            shape = model.shapes.get(name)
            if shape is None or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
                continue
            try:
                points, normals, lengths = object_outline(name, model.shapes, spacing, inside)
            except (ValueError, KeyError):
                continue
            half_tangents = np.column_stack([-normals[:, 1], normals[:, 0]]) * (0.5 * lengths)[:, None]
            segments.append(np.stack([points - half_tangents, points + half_tangents], axis=1))   # (n, 2 ends, 2)
            object_mask = model.preview_mask(name)
            if object_mask is not None:
                side_band = _side_band(object_mask, selection.side)
                band = side_band if band is None else band | side_band
        if segments:
            ends = np.concatenate(segments) / model.scale
            self._add_overlay(pg.PlotCurveItem(x=ends[:, :, 0].ravel(), y=ends[:, :, 1].ravel(), connect='pairs',
                                               pen=pg.mkPen(HIGHLIGHT_COLOR, width=4)), 15, self._highlight_items)
        if band is not None and model.domain_map is not None:   # the sector's pixels only
            pixel_u, pixel_v = preview_pixel_centers(model.preview[2], model.preview[0].shape)
            band &= model.domain_map.contains(pixel_u[:, None], pixel_v[None, :])
        self._show_highlight_mask(model, band)

    def _draw_field_mesh(self, model):
        """'Show mesh' in the field view: the worker session's triangles of the field's mesh when it has them, else
        the tensor cells of the results' last mesh refinement level (set_results_meshes), else the document's current
        mesh estimate; one legend line."""
        drawing = self._mesh_store.built_drawing(model.mesh_name) if self._mesh_store is not None else None
        if drawing is not None and drawing.kind == TETRAHEDRON_MESH:
            return self._draw_tetrahedron_cut(model, drawing)[:1]
        if drawing is not None:
            return self._draw_triangle_lines(model, drawing)[:1]
        adapted = self._results_meshes.get(model.mesh_name)
        if adapted is not None and adapted.kind == TENSOR_MESH:
            cells = _CellFrame.from_estimate(adapted) if adapted.domain_map is None else None
            lines = self._draw_mesh(replace(model, mesh=adapted, cells=cells))[:1]
            return [f'{html.escape(self._results_level_text.capitalize())}: {line}' for line in lines]
        return self._draw_mesh(model)[:1]

    def _draw_mesh(self, model):
        """Grid lines of the shown plane over the full grid (PML included; side views: the graded z cells) and the
        window outline; triangle meshes: the built / previewed triangles (else the estimate); legend lines."""
        mesh = model.mesh
        if mesh is not None and mesh.kind == TRIANGLE_MESH:
            return self._draw_triangle_mesh(model)
        if mesh is not None and mesh.kind == TETRAHEDRON_MESH:
            return self._draw_tetrahedron_mesh(model)
        if mesh is not None and model.domain_map is not None:
            return self._draw_mapped_mesh(model)
        grid = tensor_grid_lines(model)
        if grid is None:
            return [html.escape(canvas_texts.MESH_UNAVAILABLE_TEXT)]
        ends = grid_line_segments(grid) / model.scale
        self._add_overlay(pg.PlotCurveItem(x=ends[:, 0], y=ends[:, 1], connect='pairs', pen=pg.mkPen((0, 0, 0, 80))),
                          -4)
        self._add_window_outline(*grid['window'])
        return _plain_html(canvas_texts.tensor_mesh_texts(model, mesh, grid))

    def _draw_triangle_mesh(self, model):
        """Triangle mesh view: the built mesh while the model still gives it, else a preview of the same inputs (the
        mesh view asks for one itself up to AUTO_PREVIEW_MAX_ELEMENTS); without either the estimate. Legend lines."""
        drawing = self._element_drawing(model)
        if drawing is not None:
            return self._draw_triangle_lines(model, drawing)
        return self._element_estimate_lines(model)

    def _add_window_outline(self, u0, u1, v0, v1):
        """Dashed outline of the window rectangle."""
        outline = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1], [u0, v0]])
        self._add_overlay(self._polyline_item([outline], pg.mkPen('#606060', width=1,
                                                                  style=QtCore.Qt.PenStyle.DashLine)), -3)

    def _draw_element_edges(self, model, drawing, edge_sets):
        """Element edge pairs of a MeshDrawing (edge_sets: (pairs, alpha), drawn in order) and the dashed outline of
        its window."""
        inverse_scale = 1.0 / model.scale
        for pairs, alpha in edge_sets:
            if len(pairs):
                self._add_overlay(pg.PlotCurveItem(x=pairs[:, 0] * inverse_scale, y=pairs[:, 1] * inverse_scale,
                                                   connect='pairs', pen=pg.mkPen((0, 0, 0, alpha))), -4)
        self._add_window_outline(*element_window_extent(drawing, model.scene_axes))

    def _draw_triangle_lines(self, model, drawing):
        """Element edges of a MeshDrawing (absorbing-ring edges fainter) and the dashed window outline; legend lines."""
        mesh_lines = drawing.lines
        self._draw_element_edges(model, drawing, ((mesh_lines.ring_segments, 45), (mesh_lines.segments, 90)))
        return _plain_html(canvas_texts.triangle_drawing_texts(drawing))

    def _draw_mapped_mesh(self, model):
        """Polar / spherical mesh: the arcs (r edges) and rays (angle edges) of the logical grid; legend lines."""
        polylines, r_step, angle_step = mapped_mesh_polylines(model)
        self._add_overlay(self._polyline_item(polylines, pg.mkPen((0, 0, 0, 80))), -4)
        return _plain_html(canvas_texts.mapped_mesh_texts(model.mesh, model.domain_map, r_step, angle_step))

    # ---- view range ----
    def _reset_view_if_needed(self, model):
        """Fit the view when the view plane, domain size, scale or stretch changed, or the geometry / mesh view's PML
        cell counts / triangle ring changed since its last draw; a mode switch, a new field or another sweep value
        (sliders, running sweep) keeps the user's zoom (the A button fits)."""
        field_extent = self._display[1] if self.mode == 'field' and self._display is not None else None
        plane_key, mode_detail, boxes = fit_state(model, self.mode, field_extent, self._stretch_z)
        stretched = plane_key[3]
        fitted_plane_key, fitted_detail = self._view_key or (None, None)
        if self._view_key is not None and model.sweep_value != self._view_sweep_value:
            # another sweep value (slider, running sweep) keeps the zoom like a mode switch; a new length unit rescales
            # the shown range so the same region stays in view
            self._view_sweep_value = model.sweep_value
            fitted_scale = fitted_plane_key[2]
            if fitted_scale != model.scale:
                factor = fitted_scale / model.scale
                (x0, x1), (y0, y1) = self._view_box.viewRange()
                self._plot.setRange(xRange=(x0 * factor, x1 * factor), yRange=(y0 * factor, y1 * factor), padding=0)
            self._view_key = (plane_key, fitted_detail if mode_detail is None else mode_detail)
            return
        if plane_key == fitted_plane_key:
            if mode_detail is not None:
                self._view_key = (plane_key, mode_detail)
            if fitted_detail is None or mode_detail is None or fitted_detail == mode_detail:
                return                   # first draw of this mode on the fitted plane, or nothing moved: keep the zoom
        # a fit from the field view leaves no detail: the next geometry / mesh draw records it without a fit
        key = (plane_key, mode_detail)
        box = fit_box(boxes)
        if box is None:
            return
        self._view_key = key
        self._view_sweep_value = model.sweep_value
        x0, x1, y0, y1 = (value / model.scale for value in box)
        self._box_aspect = None if stretched or x1 <= x0 or y1 <= y0 else (y1 - y0) / (x1 - x0)
        self._place_plot()
        self._plot.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0.04)

    def _place_plot(self):
        """Plot frame at the top of the plot area, tight to `_box_aspect` (the whole area without one) but each view
        side at least _MIN_FRAME_FRACTION of its largest (unequal scales then); the text box takes the rest below."""
        area_width, area_height = self._plot_area.width(), self._plot_area.height()
        spacing = 2
        max_height = max(area_height - self._info_min_height - spacing, 1)
        width, height = area_width, max_height
        view_rect = self._view_box.sceneBoundingRect()
        if self._box_aspect is not None and view_rect.width() > 1 and view_rect.height() > 1:
            extra_width = self._graphics.width() - view_rect.width()     # axes, title and colour bar around the view
            extra_height = self._graphics.height() - view_rect.height()
            largest_view_width = max(area_width - extra_width, 1.0)
            largest_view_height = max(max_height - extra_height, 1.0)
            view_width = largest_view_width
            view_height = view_width * self._box_aspect
            if view_height > largest_view_height:
                view_height = largest_view_height
                view_width = view_height / self._box_aspect
            view_width = max(view_width, _MIN_FRAME_FRACTION * largest_view_width)
            view_height = max(view_height, _MIN_FRAME_FRACTION * largest_view_height)
            width = min(round(view_width + extra_width), area_width)
            height = min(round(view_height + extra_height), max_height)
        old = self._graphics.geometry()
        left = (area_width - width) // 2
        # 1 px tolerance: the measured margins round, so a re-placement after the view's resize settles
        if (abs(old.left() - left) > 1 or abs(old.width() - width) > 1 or abs(old.height() - height) > 1
                or old.top() != 0):
            self._graphics.setGeometry(left, 0, width, height)
            old = self._graphics.geometry()
        self._info_box.setGeometry(0, old.height() + spacing, area_width, max(area_height - old.height() - spacing, 0))
        self._update_browser_button()

    # ---- hover readout ----
    def _on_mouse_moved(self, event_args):
        scene_position = event_args[0]
        if not self._view_box.sceneBoundingRect().contains(scene_position):
            return
        view_position = self._view_box.mapSceneToView(scene_position)
        if self._tool == 'polygon' and self._polygon_vertices:
            self._update_polygon_preview((view_position.x(), view_position.y()))
        model = self._model
        x, y = view_position.x() * model.scale, view_position.y() * model.scale   # (u, v) in side views
        u_axis, v_axis = self._shown_axes(model)
        text = canvas_texts.position_text(u_axis, v_axis, x, y, model.scale, model.unit)
        detail = ''
        if self.mode == 'field' and self._display is not None:
            values, extent = self._display
            detail = field_readout(self._current_field, values, extent, self._native, x, y)
        elif self.mode == 'mesh' and model.cells is not None:
            detail = canvas_texts.mesh_readout(model, x, y)
        elif self.mode == 'geometry' and model.preview is not None:
            detail = canvas_texts.material_readout(model, x, y)
        self.cursor_info.emit(f'{text}   {detail}' if detail else text)
