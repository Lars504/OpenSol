"""Solve flow window (Solvers > Show solve flow): the model.solve_flow chart of the document drawn as boxes and arrows,
and for the clicked step its solver choice, memory items and run-time items with the ops they are priced from."""
import html
import math
import sys
import traceback

from PySide6 import QtCore, QtGui, QtWidgets

from ..core.gpu_memory import format_bytes
from ..core.solve_method import TERMS
from ..core.time_estimate import format_seconds
from ..model.solve_flow import MEMORY_GROUPS, TIME_SOURCES, op_text, solve_flow
from .forms import hint_label, rich_tooltip
from .helpers import ask_save_path, mesh_color

BOX_WIDTH = 280           # fits 'estimated 2.26 GiB + 3.42 GiB factor · 4.15 min' (the box tooltip has it in full)
BOX_HEIGHT = 70
WIDE_BOX_WIDTH = 520      # largest width of a box spanning several lanes (model, couplings, study, results)
LANE_WIDTH = 300
ROW_HEIGHT = 94
LOOP_SPACING = 30
_PADDING = 9.0            # box text / bar inset
_BAR_HEIGHT = 3.0
_REFRESH_DELAY_MS = 400
_PICTURE_SCALE = 2.0
_TAG_POINTS = 7.0         # box texts at 100 % zoom
_TITLE_POINTS = 10.0
_TEXT_POINTS = 8.5
_MEASURED_LINE = 16.0     # extra box height for the measured line once a run of this model exists
_WHEEL_ZOOM_BASE = 1.0015 # zoom factor per wheel angle unit (120 units = one notch: about 20 %)
_CHART_MAX_SHARE = 0.5    # opening chart pane: the chart's width at 100 %, at most this share of the window
# box fills per step kind (light: the box text is always dark, whatever the application theme)
_KIND_COLORS = {'model': '#dbe7f6', 'mesh': '#d5eee8', 'materials': '#e4efd0', 'setup': '#e2f2df',
                'physics_work': '#c6e6c0', 'solver': '#fbe1c4', 'couplings': '#e5dcf3',
                'output': '#e6e6e6', 'unplaced': '#f6cccc'}
_BORDER_COLOR = '#5a6470'
_SELECTED_COLOR = '#1d5fbf'
_TEXT_COLOR = '#1b1f24'
_SUBTEXT_COLOR = '#4a525c'
_MEMORY_BAR_COLOR = '#3f7fbf'
_TIME_BAR_COLOR = '#d9822b'
_BAR_TRACK_COLOR = QtGui.QColor(0, 0, 0, 22)
_TAG_COLOR = '#6b7480'
_MEASURED_COLOR = '#22663a'
# row kind shown in the corner of each box
_KIND_TAGS = {'model': 'MODEL', 'mesh': 'MESH', 'materials': 'MATERIALS', 'setup': 'SET-UP',
              'physics_work': 'PHYSICS WORK', 'solver': 'SOLVER JOB', 'couplings': 'COUPLINGS',
              'output': 'RESULTS', 'unplaced': 'UNPLACED'}
_OTHER_BOX_COLOR = '#7a828c'   # solve steps another box does (details panel)
# lifetime grid fills: graphics card arrays, direct-solver factors, processor (main) memory
_GRID_COLORS = ('#8fbbe6', '#f0b46e', '#c3c9d1')
_LINK_COLOR = '#8a4fbf'
_LOOP_COLOR = '#7a5c2e'
_INTRO = ('Every step of a run of this model, top to bottom: the build (mesh, materials, the set-up of each physics, '
          'couplings), the study, and the results. A physics has a set-up box in the build (it and its solvers are '
          'created, with what they keep in memory from then on) and a work box in the study, which names the study '
          'step; each of its solvers has a box below that, with what it allocates and computes. Each box shows the '
          'graphics card memory it holds at its peak (arrays, plus the stored factors of a direct solver) and its '
          'run time, on a model run '
          'on the processor its main memory (blue bar: share of the memory, orange bar: share of the run time); '
          'click a box for the items and what they are computed from. Totals lists the largest arrays of the run, '
          'when they are held and the work at their box. Brackets on the right are repetitions (sweeps, sectors, '
          'refinement levels). After a Build / Compute of this model the measured values appear below the estimates '
          '(green), in the same terms; a factor size is the direct solver\'s own figure (reported). Times are '
          'the whole run: with a sweep, every sweep value together (click a box for each value). The chart follows '
          'the model as you edit it; nothing is run. Mouse wheel zooms, drag pans.')


def show_solve_flow(document, parent):
    """Show (raise) the solve flow window of the document, made on first use as a child of the main window: the first
    ancestor of parent holding the WorkerBridge (`bridge`: measured values of the last run), else parent's window."""
    window = parent
    while window is not None and not hasattr(window, 'bridge'):
        window = window.parentWidget()
    bridge = getattr(window, 'bridge', None)
    window = window if window is not None else parent.window()
    for dialog in window.findChildren(SolveFlowDialog):
        if dialog.document is document:
            break
    else:
        dialog = SolveFlowDialog(document, window, bridge)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog


class SolveFlowDialog(QtWidgets.QDialog):
    """Non-modal window: flow chart (left) and the selected step's details (right); redrawn after document edits
    (debounced, only while visible), estimate changes (issues_invalidated: budgets, built element counts) and the end
    of every build / run of the bridge (measured values, shown only while the bridge's results are of this model)."""

    def __init__(self, document, parent=None, bridge=None):
        super().__init__(parent)
        self.document = document
        self.bridge = bridge
        self.flow = None
        self._boxes = {}
        self._measured_note = ''
        self._selected_key = None
        self._dirty = True
        self._fitted = False
        self.setWindowTitle('Solve flow')
        self.setModal(False)
        self.resize(1320, 840)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(hint_label(_INTRO))
        buttons = QtWidgets.QHBoxLayout()
        fit_button = QtWidgets.QPushButton('Fit to window')
        fit_button.setToolTip(rich_tooltip('Show the whole chart (the mouse wheel zooms, drag to pan).'))
        fit_button.clicked.connect(lambda _checked=False: self._fit())
        actual_button = QtWidgets.QPushButton('100 %')
        actual_button.clicked.connect(lambda _checked=False: self._zoom_to(1.0))
        save_button = QtWidgets.QPushButton('Save picture…')
        save_button.clicked.connect(lambda _checked=False: self._save_picture())
        overview_button = QtWidgets.QPushButton('Totals')
        overview_button.setToolTip(rich_tooltip('Show the estimate totals and notes instead of a step.'))
        overview_button.clicked.connect(lambda _checked=False: self._select(None))
        for button in (fit_button, actual_button, save_button, overview_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.scene = QtWidgets.QGraphicsScene(self)
        self.scene.selectionChanged.connect(self._on_selection_changed)
        self.view = _FlowView(self.scene)
        self.details = QtWidgets.QTextBrowser()
        self.details.setOpenLinks(False)
        self.details.setMinimumWidth(320)
        self.details.document().setDefaultStyleSheet(_DETAILS_CSS)
        self.view.setMinimumWidth(360)
        splitter.addWidget(self.view)
        splitter.addWidget(self.details)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)
        self._splitter = splitter
        self._split_set = False
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_REFRESH_DELAY_MS)
        self._timer.timeout.connect(self.refresh)
        document.changed.connect(self._on_document_changed)
        document.issues_invalidated.connect(self._schedule)
        if bridge is not None:
            for signal in (bridge.built, bridge.build_failed, bridge.study_finished):
                signal.connect(lambda _event: self._schedule())
            bridge.study_failed.connect(lambda _message, _traceback: self._schedule())

    # refresh

    def _on_document_changed(self, _section, _origin):
        self._schedule()

    def _schedule(self):
        self._dirty = True
        if self.isVisible():
            self._timer.start()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._split_set:   # the text browser's size hint would otherwise take most of the width
            self._split_set = True
            total = max(self._splitter.width(), 2)
            self._splitter.setSizes([int(total * _CHART_MAX_SHARE), total - int(total * _CHART_MAX_SHARE)])
        if self._dirty:
            self.refresh()

    def refresh(self):
        """Rebuild the flow from the document's cached estimates and redraw it, keeping the selected step."""
        if not self.isVisible():
            self._dirty = True
            return
        self._dirty = False
        document = self.document
        keep = self._selected_key
        self.scene.blockSignals(True)
        try:
            self.scene.clear()
            self._boxes = {}
            self.flow = None
            estimates, _errors = document.used_mesh_estimates()
            run_time, message = document.run_time_estimate()
            study_time, _ = document.time_estimate()
            build_record, study_summary, self._measured_note = self._measured()
            self.flow = solve_flow(document.spec, document.registry, document.parameters(), estimates,
                                   document.memory_estimate(), document.plain_roles(), run_time,
                                   document.time_overheads(), study_time, message, build_record, study_summary,
                                   document.study_time_overheads())
            self._boxes = _draw_flow(self.scene, self.flow, document.spec)
            self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-24, -24, 24, 24))
        except Exception:   # a solve_flow / drawing bug: shown in the window and logged, never a blank window
            self.scene.clear()
            self._boxes, self.flow = {}, None
            self.details.setHtml('<h3 style="color:#b00020">The solve flow could not be drawn</h3>'
                                 '<p>This is a bug in the solve flow; the traceback is also in the Messages tab.</p>'
                                 f'<pre>{html.escape(traceback.format_exc())}</pre>')
            sys.excepthook(*sys.exc_info())
            return
        finally:
            self.scene.blockSignals(False)
        self._select(keep if keep in self._boxes else None)
        if not self._fitted:
            self._fitted = True
            QtCore.QTimer.singleShot(0, self._open_view)

    def _measured(self):
        """(build record, study summary, note) of the bridge's last build / run when its results are of the current
        model (results_inputs equal), else (None, None, why there are no measured values)."""
        bridge = self.bridge
        if bridge is None:
            return None, None, 'Measured values: not available in this window.'
        spec = bridge.results_spec
        if spec is None or (bridge.last_build_summary is None and bridge.last_study_summary is None):
            return None, None, 'Measured values: Build or Compute this model to compare them with the estimates.'
        if not self.document.results_current(spec):
            return None, None, 'Measured values hidden: the model changed after the last build / run.'
        note = ('Measured values: from the last build of this model (Compute to measure the study too).'
                if bridge.last_study_summary is None else 'Measured values: from the last run of this model.')
        return bridge.last_build_summary, bridge.last_study_summary, note

    # selection and details

    def _on_selection_changed(self):
        selected = [item for item in self.scene.selectedItems() if isinstance(item, _StepBox)]
        self._selected_key = selected[0].key if selected else None
        self._show_details()

    def _select(self, key):
        self.scene.blockSignals(True)
        try:
            self.scene.clearSelection()
            if key is not None:
                self._boxes[key].setSelected(True)
        finally:
            self.scene.blockSignals(False)
        self._selected_key = key
        self._show_details()

    def _show_details(self):
        if self.flow is None:
            self.details.setHtml('')
            return
        if self._selected_key is None:
            self.details.setHtml(_overview_html(self.flow, self._measured_note))
        else:
            self.details.setHtml(_step_html(self.flow, self.flow.step(self._selected_key)))

    # view actions

    def _open_view(self):
        """Opening view: 100 % zoom, the chart pane as wide as the chart (frame and scroll bar included), at most
        _CHART_MAX_SHARE of the window."""
        rect = self.scene.sceneRect()
        if not rect.isValid():
            return
        view = self.view
        scroll_bar_width = view.style().pixelMetric(QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent, None, view)
        chart_width = math.ceil(rect.width()) + 2 * view.frameWidth() + scroll_bar_width
        total = max(self._splitter.width() - self._splitter.handleWidth(), 2)
        chart_width = max(min(chart_width, int(total * _CHART_MAX_SHARE)), view.minimumWidth())
        self._splitter.setSizes([chart_width, total - chart_width])
        QtCore.QTimer.singleShot(0, lambda: self._zoom_to(1.0))   # after the splitter has laid out the new width

    def _fit(self):
        """Scale to show the whole chart."""
        rect = self.scene.sceneRect()
        viewport = self.view.viewport().rect()
        if not rect.isValid() or viewport.width() < 10 or viewport.height() < 10:
            return
        self._zoom_to(min(viewport.width() / rect.width(), viewport.height() / rect.height()))

    def _zoom_to(self, scale):
        """Set the zoom to scale, centred across and showing the top of the chart."""
        rect = self.scene.sceneRect()
        self.view.resetTransform()
        self.view.scale(scale, scale)
        visible_height = self.view.viewport().height() / scale
        top = rect.top() + 0.5 * min(visible_height, rect.height())
        self.view.centerOn(QtCore.QPointF(rect.center().x(), top))

    def _save_picture(self):
        path = ask_save_path(self, self.document, 'Save solve flow picture', 'solve_flow.png', (('PNG image', '.png'),))
        if not path:
            return
        selected = list(self.scene.selectedItems())
        self.scene.clearSelection()   # no selection outline in the file
        rect = self.scene.itemsBoundingRect().adjusted(-16, -16, 16, 16)
        image = QtGui.QImage(int(rect.width() * _PICTURE_SCALE), int(rect.height() * _PICTURE_SCALE),
                             QtGui.QImage.Format.Format_ARGB32)
        image.fill(QtGui.QColor('white'))
        painter = QtGui.QPainter(image)
        try:
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing)
            self.scene.render(painter, QtCore.QRectF(image.rect()), rect)
        finally:
            painter.end()
        for item in selected:
            item.setSelected(True)
        if not image.save(path):
            QtWidgets.QMessageBox.warning(self, 'Save picture', f'Could not write {path}')


class _FlowView(QtWidgets.QGraphicsView):
    """Graphics view: drag to pan, the mouse wheel zooms about the cursor."""

    def __init__(self, scene):
        super().__init__(scene)
        self.setRenderHints(QtGui.QPainter.RenderHint.Antialiasing | QtGui.QPainter.RenderHint.TextAntialiasing
                            | QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter | QtCore.Qt.AlignmentFlag.AlignTop)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta:
            factor = _WHEEL_ZOOM_BASE ** delta
            self.scale(factor, factor)
        event.accept()


class _StepBox(QtWidgets.QGraphicsPathItem):
    """Rounded, selectable box of one FlowStep that paints its own texts (kind tag, title, subtitle, estimate line,
    each one elided line) and its memory / time bars; no Qt selection outline: a thicker blue border instead."""

    def __init__(self, step, rect, fill, border, shares, lines):
        super().__init__()
        self.key = step.key
        self._rect = rect
        self._shares = shares   # (memory share, time share) of the largest step, 0 = no bar
        self._border = QtGui.QColor(border)
        path = QtGui.QPainterPath()
        path.addRoundedRect(rect, 9.0, 9.0)
        self.setPath(path)
        self.setBrush(QtGui.QColor(fill))
        self._set_border(False)
        self.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self._tag = _KIND_TAGS.get(step.kind, step.kind.upper())
        self._title, self._subtitle = step.title, step.subtitle
        self._estimate, self._measured = lines   # _box_lines

    def _set_border(self, selected):
        pen = QtGui.QPen(QtGui.QColor(_SELECTED_COLOR) if selected else self._border, 3.0 if selected else 1.3)
        self.setPen(pen)

    def itemChange(self, change, value):
        if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self._set_border(bool(value))
        return super().itemChange(change, value)

    def paint(self, painter, option, widget=None):
        option = QtWidgets.QStyleOptionGraphicsItem(option)
        option.state = option.state & ~QtWidgets.QStyle.StateFlag.State_Selected
        super().paint(painter, option, widget)
        rect = self._rect
        left, width = rect.left() + _PADDING, rect.width() - 2.0 * _PADDING
        painter.save()
        try:
            painter.setClipRect(rect.adjusted(1.0, 1.0, -1.0, -1.0))
            tag_font, title_font, text_font = _box_fonts()
            tag_metrics = QtGui.QFontMetricsF(tag_font)
            title_metrics = QtGui.QFontMetricsF(title_font)
            baseline = rect.top() + _PADDING - 2.0 + title_metrics.ascent()
            tag_width = tag_metrics.horizontalAdvance(self._tag)
            painter.setFont(tag_font)
            painter.setPen(QtGui.QColor(_TAG_COLOR))
            painter.drawText(QtCore.QPointF(rect.right() - _PADDING - tag_width, baseline), self._tag)
            painter.setFont(title_font)
            painter.setPen(QtGui.QColor(_TEXT_COLOR))
            painter.drawText(QtCore.QPointF(left, baseline),
                             _elided(self._title, title_font, width - tag_width - 8.0))
            text_metrics = QtGui.QFontMetricsF(text_font)
            painter.setFont(text_font)
            painter.setPen(QtGui.QColor(_SUBTEXT_COLOR))
            for text, color in ((self._subtitle, _SUBTEXT_COLOR), (self._estimate, _SUBTEXT_COLOR),
                                (self._measured, _MEASURED_COLOR)):
                baseline += text_metrics.lineSpacing() + 1.0
                if text:
                    painter.setPen(QtGui.QColor(color))
                    painter.drawText(QtCore.QPointF(left, baseline), _elided(text, text_font, width))
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            for offset, (share, color) in enumerate(zip(self._shares, (_MEMORY_BAR_COLOR, _TIME_BAR_COLOR))):
                if share <= 0.0:
                    continue
                top = rect.bottom() - _PADDING - 1.0 - (1 - offset) * (_BAR_HEIGHT + 2.0)
                painter.setBrush(_BAR_TRACK_COLOR)
                painter.drawRect(QtCore.QRectF(left, top, width, _BAR_HEIGHT))
                painter.setBrush(QtGui.QColor(color))
                painter.drawRect(QtCore.QRectF(left, top, max(width * share, 3.0), _BAR_HEIGHT))
        finally:
            painter.restore()


_FONTS = []


def _box_fonts():
    """(tag, title, text) QFonts of the box texts, made once (after the QApplication exists)."""
    if not _FONTS:
        tag, title, text = QtGui.QFont(), QtGui.QFont(), QtGui.QFont()
        tag.setPointSizeF(_TAG_POINTS)
        tag.setWeight(QtGui.QFont.Weight.DemiBold)
        tag.setLetterSpacing(QtGui.QFont.SpacingType.PercentageSpacing, 108.0)
        title.setPointSizeF(_TITLE_POINTS)
        title.setWeight(QtGui.QFont.Weight.DemiBold)
        text.setPointSizeF(_TEXT_POINTS)
        _FONTS.extend((tag, title, text))
    return tuple(_FONTS)


def _share(value, largest) -> float:
    """value / largest in [0, 1]; 0 for a zero or non-finite pair (NaN geometry can crash Qt's painter)."""
    if not largest or not math.isfinite(largest) or not math.isfinite(value):
        return 0.0
    return min(max(float(value) / float(largest), 0.0), 1.0)


def _elided(text, font, width) -> str:
    return QtGui.QFontMetricsF(font).elidedText(text, QtCore.Qt.TextElideMode.ElideRight, max(width, 0.0))


def _card_memory_text(arrays, factors, factor_word) -> str:
    """'2.26 GiB + 3.42 GiB factor' of a step's graphics card arrays and direct-solver factors (None: none; arrays
    below zero: '833.0 KiB freed', a build stage that released more than it allocated)."""
    parts = []
    if arrays is not None:
        parts.append(f'{format_bytes(-arrays)} freed' if arrays < 0 else format_bytes(arrays))
    if factors is not None:
        parts.append(f'{format_bytes(factors)} {factor_word}')
    return ' + '.join(parts)


def _box_lines(flow, step) -> tuple:
    """(estimate line, measured line) of a step's box, both in the same terms: the graphics card arrays at the step's
    peak, its direct-solver factors (measured line: the direct solver's reported figure) and its time. A step
    holding nothing on the graphics card shows its main memory instead; a model run on the processor all its memory."""
    estimate = []
    if step.memory:
        if flow.backend == 'cpu':
            estimate.append(f'{format_bytes(step.peak_bytes)} main memory')
        elif step.pool_bytes or step.factor_bytes:
            estimate.append(_card_memory_text(step.pool_bytes or None, step.factor_bytes or None, 'factor'))
        else:
            estimate.append(f'{format_bytes(step.host_bytes)} main memory')
    if step.time:
        estimate.append(format_seconds(step.time_seconds))
    if step.not_estimated:
        estimate.append(f'{len(step.not_estimated)} not estimated')
    measured = []
    if step.measured_pool_bytes is not None or step.reported_factor_bytes is not None:
        measured.append(_card_memory_text(step.measured_pool_bytes, step.reported_factor_bytes, 'reported'))
    if step.measured_seconds is not None:
        measured.append(format_seconds(step.measured_seconds))
    return (('estimated ' if flow.measured and estimate else '') + '  ·  '.join(estimate),
            'measured ' + '  ·  '.join(measured) if flow.measured and measured else '')


# --- drawing --------------------------------------------------------------------------------------------------------

def _box_rect(step, extra=0.0) -> QtCore.QRectF:
    """Scene rectangle of a step: centred over its lanes, one lane's box width per lane (capped for wide steps);
    extra: added box (and row) height (the measured line)."""
    span = step.lane_end - step.lane_start
    width = BOX_WIDTH if span <= 1.0 else min(span * LANE_WIDTH - (LANE_WIDTH - BOX_WIDTH), WIDE_BOX_WIDTH)
    centre = 0.5 * (step.lane_start + step.lane_end) * LANE_WIDTH
    return QtCore.QRectF(centre - 0.5 * width, step.row * (ROW_HEIGHT + extra), width, BOX_HEIGHT + extra)


def _draw_flow(scene, flow, spec) -> dict:
    """Draw arrows, coupling links, loops and step boxes (the row kind is each box's tag); returns {step key:
    _StepBox}."""
    extra = _MEASURED_LINE if flow.measured else 0.0
    rects = {step.key: _box_rect(step, extra) for step in flow.steps}
    largest_bytes = max((step.peak_bytes for step in flow.steps), default=0)
    largest_seconds = max((step.time_seconds for step in flow.steps), default=0.0)
    right = max((rect.right() for rect in rects.values()), default=flow.lanes * LANE_WIDTH)
    arrow_pen = QtGui.QPen(QtGui.QColor(_BORDER_COLOR), 1.2)
    for step in flow.steps:
        for before in step.after:
            if before in rects:
                _draw_arrow(scene, rects[before], rects[step.key], arrow_pen)
    for index, link in enumerate(flow.links):
        if link.source in rects and link.target in rects:
            _draw_link(scene, rects[link.source], rects[link.target], link.label, index)
    for index, loop in enumerate(flow.loops):
        _draw_loop(scene, loop, right + 18 + index * LOOP_SPACING, extra)
    boxes = {}
    for step in flow.steps:
        border = (mesh_color(spec, step.key.split(':', 1)[1]) if step.kind in ('mesh', 'materials')
                  else _BORDER_COLOR)
        shares = tuple(_share(value, largest) for value, largest in ((step.peak_bytes, largest_bytes),
                                                                     (step.time_seconds, largest_seconds)))
        lines = _box_lines(flow, step)
        box = _StepBox(step, rects[step.key], _KIND_COLORS.get(step.kind, '#eeeeee'), border, shares, lines)
        box.setZValue(2)
        box.setToolTip(rich_tooltip(step.title, step.subtitle, '\n'.join(line for line in lines if line),
                                    step.explanation))
        scene.addItem(box)
        boxes[step.key] = box
    return boxes


def _draw_arrow(scene, source, target, pen):
    """Cubic arrow from the bottom centre of source to the top centre of target (a split fans out from one point)."""
    start = QtCore.QPointF(source.center().x(), source.bottom())
    end = QtCore.QPointF(target.center().x(), target.top())
    middle = 0.5 * (start.y() + end.y())
    path = QtGui.QPainterPath(start)
    path.cubicTo(QtCore.QPointF(start.x(), middle), QtCore.QPointF(end.x(), middle), end)
    scene.addPath(path, pen).setZValue(1)
    _arrow_head(scene, end, QtCore.QPointF(0.0, 1.0), pen.color())


def _draw_link(scene, source, target, label, index):
    """Dashed coupling arc from source to target box (solver jobs or physics) with its name: below them on one row,
    else from one row to the other."""
    pen = QtGui.QPen(QtGui.QColor(_LINK_COLOR), 1.3, QtCore.Qt.PenStyle.DashLine)
    depth = 10.0 + 4.0 * (index % 3)   # inside the gap to the next row
    if abs(source.bottom() - target.bottom()) < 1.0:   # one row: an arc under both boxes
        if source == target:   # a self-coupling: a small loop under the box
            start = QtCore.QPointF(source.center().x() - 24.0, source.bottom())
            end = QtCore.QPointF(source.center().x() + 24.0, source.bottom())
        else:
            start = QtCore.QPointF(source.center().x() + 12.0, source.bottom())
            end = QtCore.QPointF(target.center().x() - 12.0, target.bottom())
        start_bend = end_bend = QtCore.QPointF(0.0, depth)
        head, label_y = QtCore.QPointF(0.0, -1.0), start.y() + 0.75 * depth
    else:   # different rows (a job of one physics, the box of another without jobs)
        down = target.top() > source.bottom()
        start = QtCore.QPointF(source.center().x() + 12.0, source.bottom() if down else source.top())
        end = QtCore.QPointF(target.center().x() - 12.0, target.top() if down else target.bottom())
        middle = 0.5 * (end.y() - start.y())
        start_bend, end_bend = QtCore.QPointF(0.0, middle), QtCore.QPointF(0.0, -middle)
        head, label_y = QtCore.QPointF(0.0, 1.0 if down else -1.0), 0.5 * (start.y() + end.y())
    path = QtGui.QPainterPath(start)
    path.cubicTo(start + start_bend, end + end_bend, end)
    scene.addPath(path, pen).setZValue(3)
    _arrow_head(scene, end, head, pen.color())
    font = QtGui.QFont()
    font.setPointSizeF(_TEXT_POINTS)
    text = scene.addSimpleText(label, font)
    text.setBrush(QtGui.QColor(_LINK_COLOR))
    width = text.boundingRect().width()
    text.setPos(0.5 * (start.x() + end.x()) - 0.5 * width, label_y)
    text.setZValue(3)


def _draw_loop(scene, loop, x, extra=0.0):
    """Bracket at x from the top of first_row to the bottom of last_row, an arrow back up and its title."""
    pen = QtGui.QPen(QtGui.QColor(_LOOP_COLOR), 1.6)
    row_height, box_height = ROW_HEIGHT + extra, BOX_HEIGHT + extra
    top, bottom = loop.first_row * row_height + 4.0, loop.last_row * row_height + box_height - 4.0
    path = QtGui.QPainterPath(QtCore.QPointF(x - 10.0, bottom))
    path.lineTo(x, bottom)
    path.lineTo(x, top)
    path.lineTo(x - 10.0, top)
    item = scene.addPath(path, pen)
    item.setToolTip(rich_tooltip(f'{loop.title}: {loop.text}'))
    _arrow_head(scene, QtCore.QPointF(x - 10.0, top), QtCore.QPointF(-1.0, 0.0), pen.color())
    font = QtGui.QFont()
    font.setPointSizeF(_TEXT_POINTS)
    text = scene.addSimpleText(loop.title, font)
    text.setBrush(QtGui.QColor(_LOOP_COLOR))
    text.setRotation(90.0)
    text.setPos(x + 4.0 + text.boundingRect().height(), top + 6.0)
    text.setToolTip(rich_tooltip(f'{loop.title}: {loop.text}'))


def _arrow_head(scene, tip, direction, color):
    """Filled triangle at tip pointing along the unit vector direction."""
    size = 7.0
    normal = QtCore.QPointF(-direction.y(), direction.x())
    base = tip - direction * size
    polygon = QtGui.QPolygonF([tip, base + normal * (0.5 * size), base - normal * (0.5 * size)])
    head = scene.addPolygon(polygon, QtGui.QPen(QtCore.Qt.PenStyle.NoPen), QtGui.QBrush(color))
    head.setZValue(3)


# --- details --------------------------------------------------------------------------------------------------------

_DETAILS_CSS = '''
h3 { margin-top: 2px; margin-bottom: 2px; }
h4 { margin-top: 14px; margin-bottom: 4px; }
p.sub { color: gray; margin-top: 0px; }
p.note { color: gray; }
table.facts td.name { color: gray; padding-right: 14px; }
table.items { margin-top: 2px; }
table.items th { background-color: #e9edf2; color: #1b1f24; padding: 4px 8px; text-align: left; }
table.items td { padding: 4px 8px; border-bottom: 1px solid #d8dde3; vertical-align: top; }
td.number { text-align: right; white-space: nowrap; }
td.grid { text-align: right; white-space: nowrap; font-size: small; border-left: 1px solid #d8dde3; }
td.list { text-align: right; }
span.small { color: gray; font-size: small; }
code { font-family: monospace; font-size: small; }
'''


def _units(count, unit) -> str:
    """'1 upload', '8 passes', '2.5e+04 iterations'."""
    if count == 1:
        return f'1 {unit}'
    plural = unit + ('es' if unit.endswith(('s', 'sh', 'ch', 'x')) else 's')
    return f'{count:.4g} {plural}'


def _story_html(flow) -> str:
    """The run from the user's side, one line per stage in run order: the meshes, the materials, the set-up of each
    physics, per study step the solve steps of the physics at work in it (their FlowMethod; without one: what the
    study step does) and the results."""
    several = sum(1 for step in flow.steps if step.kind == 'setup') > 1

    def box_line(step):
        return f'<b>{html.escape(step.title)}</b>: {html.escape(step.subtitle)}'

    lines = [box_line(step) for step in flow.steps if step.kind in ('mesh', 'materials', 'setup')]
    for stage in flow.stages:   # the study's steps: the solve steps of the physics at work, else what the step does
        name = stage.title + (f' ({stage.subtitle})' if stage.subtitle else '')
        works = [flow.step(key) for key in stage.boxes if flow.step(key).kind == 'physics_work']
        listed = False
        for work in works:
            method = flow.method_of(work)
            if method is None:
                continue
            listed = True
            prefix = f'{html.escape(work.title)}: ' if several else ''
            lines += [f'<b>{prefix}{html.escape(item.step.title)}</b><br>{html.escape(item.step.text)}'
                      for item in method.steps]
        unlisted = [work.title for work in works if flow.method_of(work) is None]
        if unlisted and listed:
            lines.append(f"<b>{html.escape(name)}</b>: also {html.escape(', '.join(unlisted))} (solve steps not "
                         'listed yet)')
        elif not listed:
            lines.append(f'<b>{html.escape(name)}</b><br>{html.escape(stage.explanation)}')
    lines += [box_line(step) for step in flow.steps if step.kind == 'output']
    if not lines:
        return ''
    return '<h3>How this model is solved</h3><ol>' + ''.join(f'<li>{line}</li>' for line in lines) + '</ol>'


def _overview_html(flow, measured_note='') -> str:
    parts = [_story_html(flow), '<h3>Solve flow totals</h3>',
             _totals_table(flow) if flow.totals else '<p>No estimates.</p>', _largest_html(flow)]
    if flow.study_rest is not None and not any(step.study_rest is not None for step in flow.steps):
        # several physics: the untimed study time is no single box's
        parts.append('<h4>Measured study time outside the solver timers</h4>'
                     '<table class="items" width="100%" cellspacing="0">'
                     '<tr><th>Timer</th><th>Memory change</th><th>Time taken</th></tr>'
                     + _study_rest_row(flow, flow.study_rest) + '</table>')
    if measured_note:
        parts.append(f'<p style="color:{_MEASURED_COLOR}">{html.escape(measured_note)}</p>')
    if flow.notes:
        parts.append('<h4>Notes</h4><ul>' + ''.join(f'<li>{html.escape(note)}</li>' for note in flow.notes) + '</ul>')
    parts.append('<p class="note">Memory items are the arrays each step stores, counted from the model (one build); '
                 'time items are the whole run, every sweep value, sector and estimation run included, priced with '
                 'the speed measured on this computer (python -m open_sol profile). Measured: the memory and time each '
                 'build stage took (times summed over every build), the run times the study recorded and the run time '
                 'outside the builds and the study. Memory is measured per step, not per item: the kept arrays per '
                 'build stage, the arrays of each phase the study measures, and the arrays\' peak for the whole '
                 'model. Reported: the direct solver\'s own figures for its factors, which it allocates itself, so '
                 'they cannot be measured. Click a box for its items.</p>')
    return ''.join(parts)


def _wrapping_number(text) -> str:
    """Escaped value text that breaks only between ' / '-separated values and inside a trailing ' (note)' (a nowrap
    cell of a long list of sweep values or of a note widens the table past the panel and squeezes the name column to
    one letter per line)."""
    values, bracket, note = str(text).partition(' (')
    return (' / '.join(html.escape(part).replace(' ', '&nbsp;') for part in values.split(' / '))
            + (' ' + html.escape('(' + note) if bracket else ''))


def _totals_table(flow) -> str:
    rows = []
    show_reported = flow.measured and any(reported is not None for *_, reported in flow.totals)
    for name, estimate, measured, reported in flow.totals:
        name = str(name)
        indent = '&nbsp;' * (2 * (len(name) - len(name.lstrip(' '))))   # a part of the row above it
        cells = (f'<td>{indent}{html.escape(name.lstrip(" "))}</td>'
                 f'<td class="number">{html.escape(str(estimate))}</td>'
                 + (f'<td class="list" style="color:{_MEASURED_COLOR}">{_wrapping_number(measured or "—")}</td>'
                    if flow.measured else '')
                 + (f'<td class="list">{_wrapping_number(reported or "—")}</td>' if show_reported else ''))
        rows.append(f'<tr>{cells}</tr>')
    header = ('<tr><th width="40%"></th><th>Estimated</th>' + ('<th>Measured</th>' if flow.measured else '')
              + ('<th>Reported</th>' if show_reported else '') + '</tr>')
    return '<table class="items" width="100%" cellspacing="0">' + header + ''.join(rows) + '</table>'


def _largest_html(flow, count=8, work_items=2) -> str:
    """The largest memory items of the model: when each is held, the step (box) it belongs to and the largest work
    items of that step (what is computed with it)."""
    largest = flow.largest_memory(count)
    if not largest:
        return ''
    rows = []
    for step, entry in largest:
        work = sorted(step.time, key=lambda time_entry: -time_entry.seconds)[:work_items]
        work_text = '<br>'.join(f'{html.escape(time_entry.label)} '
                                f'<span class="small">{format_seconds(time_entry.seconds)}</span>'
                                for time_entry in work) or '—'
        where = (step.title + (f' · {step.subtitle}' if step.kind == 'solver' and step.subtitle else '')
                 + f' ({_KIND_TAGS.get(step.kind, step.kind).lower()})')
        rows.append(f'<tr><td>{html.escape(entry.label)}<br><span class="small">'
                    f'{html.escape(MEMORY_GROUPS.get(entry.group, entry.group).format(phase=entry.phase))}</span></td>'
                    f'<td>{html.escape(where)}</td><td class="number">{format_bytes(entry.bytes)}</td>'
                    f'<td>{work_text}</td></tr>')
    return ('<h4>Largest memory items</h4><p class="note">The big arrays of the run, when they are held, the box they '
            'belong to and the largest work items of that box (click the box for all of them).</p>'
            '<table class="items" width="100%" cellspacing="0"><tr><th>Item</th><th>Box</th><th>Estimated</th>'
            '<th>Largest work at that box</th></tr>' + ''.join(rows) + '</table>')


def _step_html(flow, step) -> str:
    parts = [f'<h3>{html.escape(step.title)}</h3>']
    if step.subtitle:
        parts.append(f'<p class="sub">{html.escape(step.subtitle)}</p>')
    method = flow.method_of(step)
    # first what the user looks for: what is done (a set-up box), how the physics is solved (its study boxes); the
    # box's bookkeeping below
    if step.actions:
        parts.append('<h4>What is done here</h4><ol>'
                     + ''.join(f'<li><b>{html.escape(title)}</b><br>{html.escape(text)}</li>'
                               for title, text in step.actions) + '</ol>')
    if method is not None:
        parts.append(_method_steps_html(flow, step, method))
        parts.append(_method_grid_html(flow, method))
    told = bool(step.actions) or method is not None
    if told:
        parts.append('<h4>About this box</h4>')
    if step.explanation:
        parts.append(f'<p class="note">{html.escape(step.explanation)}</p>' if told
                     else f'<p>{html.escape(step.explanation)}</p>')
    if step.facts:
        parts.append(_table(step.facts))
    parts.append(_memory_html(flow, step))
    parts.append(_stages_html(flow, step))
    parts.append(_time_html(flow, step))
    if step.not_estimated:
        parts.append('<h4>Not estimated</h4><ul>'
                     + ''.join(f'<li>{html.escape(label)}</li>' for label in step.not_estimated) + '</ul>')
    return ''.join(parts)


def _measured_cell(text, number=True) -> str:
    align = ' class="number"' if number else ''
    return f'<td{align} style="color:{_MEASURED_COLOR}">{text}</td>'


def _held_where(flow, entry) -> str:
    """Where a memory entry lives, in a few words."""
    if flow.backend == 'cpu':
        return 'main memory'
    return {'host': 'processor', 'external': 'graphics card, factor',
            'external_transient': 'graphics card, factor'}.get(entry.group, 'graphics card')


def _method_steps_html(flow, step, method) -> str:
    """The solve steps of the box's physics in run order (model.solve_flow.FlowMethod): the method's name, what
    happens, the names it uses (each explained at its first step), the memory the step creates and its work; the
    steps other boxes do are grey."""
    last = len(method.steps) - 1
    rows, explained = [], set()
    for index, flow_step in enumerate(method.steps):
        color = '' if flow_step.box == step.key else f' style="color:{_OTHER_BOX_COLOR}"'
        doer = flow.step(flow_step.box)
        who = ('this box' if flow_step.box == step.key else
               f'{doer.title} ({_KIND_TAGS.get(doer.kind, doer.kind).lower()})')
        text = (f'<b>{html.escape(flow_step.step.title)}</b> <span class="small">{html.escape(who)}</span><br>'
                + html.escape(flow_step.step.text))
        for name in flow_step.step.terms:
            if name not in explained:
                explained.add(name)
                term = TERMS[name]
                text += f'<br><span class="small"><b>{html.escape(term.name)}</b>: {html.escape(term.text)}</span>'
        created = []
        for held in flow_step.creates:
            until = 'the end' if held.last >= last else f'step {held.last + 1}'
            early = f', allocated before step {held.first + 1}' if held.first < index else ''
            created.append(f'{html.escape(held.entry.label)} <b>{format_bytes(held.entry.bytes)}</b><br>'
                           f'<span class="small">{html.escape(_held_where(flow, held.entry))}, held to '
                           f'{until}{early}</span>')
        work = []
        for _box, entry in flow_step.time:
            count = entry.count if entry.repeats else entry.item.counts()[1]
            per_unit = (entry.seconds / entry.count if entry.repeats and entry.count > 0
                        else entry.item.seconds_per_unit or 0.0)
            line = (f'{html.escape(entry.label)} <b>{format_seconds(entry.seconds)}</b><br><span class="small">'
                    f'{html.escape(_units(count, entry.item.unit))} x {format_seconds(per_unit)}</span>')
            if flow.measured:
                line += (f'<br><span style="color:{_MEASURED_COLOR}">measured: '
                         f'{_measured_time_text(entry, flow.repeat_noun).replace("<br>", ", ")}</span>')
            work.append(line)
        rows.append(f'<tr><td{color}>{index + 1}</td><td{color}>{text}</td>'
                    f'<td{color}>{"<br>".join(created) or "—"}</td><td{color}>{"<br>".join(work) or "—"}</td></tr>')
    physics = html.escape(method.physics)
    note = 'Black: the steps of this box. Grey: steps of the other boxes of this physics.'
    header = '<tr><th></th><th width="50%">Step</th><th>Creates in memory</th><th>Work</th></tr>'
    return (f"<h4>How '{physics}' is solved on its mesh</h4><p class=\"note\">{note}</p>"
            '<table class="items" width="100%" cellspacing="0">' + header + ''.join(rows) + '</table>')


def _method_grid_html(flow, method) -> str:
    """What is in memory at the same time: one row per object of the method (largest first), one column per step,
    filled while the object is held; below, the sums per step with the peak step bold, how they compare with what the
    estimate books per run phase, the run's measured figures and what no step names."""
    count = len(method.steps)
    if not method.objects or not count:
        return ''
    cpu = flow.backend == 'cpu'
    peak = method.peak_step()

    def number_cell(index, text):
        return f'<td class="grid">{f"<b>{text}</b>" if index == peak else text}</td>'

    rows = []
    for held in sorted(method.objects, key=lambda held: -held.entry.bytes):
        column = 2 if held.entry.group == 'host' else 1 if held.entry.group.startswith('external') else 0
        fill = _GRID_COLORS[2 if cpu else column]
        cells = ''.join(f'<td class="grid" bgcolor="{fill}"></td>' if held.first <= index <= held.last
                        else '<td class="grid"></td>' for index in range(count))
        since = ', held from the build' if held.first < 0 else ''
        rows.append(f'<tr><td>{html.escape(held.entry.label)}<br><span class="small">'
                    f'{html.escape(_held_where(flow, held.entry))}{since}</span></td>'
                    f'<td class="number">{format_bytes(held.entry.bytes)}</td>{cells}</tr>')
    sizes = [method.held_bytes(index) for index in range(count)]
    if cpu:
        sums = [('Main memory', [sum(size) for size in sizes])]
    else:
        sums = [('Graphics card arrays', [size[0] for size in sizes])]
        if any(size[1] for size in sizes):
            sums += [('Direct-solver factors', [size[1] for size in sizes]),
                     ('Graphics card together', [size[0] + size[1] for size in sizes])]
        sums.append(('Processor memory', [size[2] for size in sizes]))
    for label, values in sums:
        rows.append(f'<tr><td colspan="2"><b>{html.escape(label)}</b></td>'
                    + ''.join(number_cell(index, format_bytes(value) if value else '')
                              for index, value in enumerate(values)) + '</tr>')
    header = ('<tr><th>Object</th><th>Size</th>'
              + ''.join(f'<th>{index + 1}</th>' for index in range(count)) + '</tr>')
    peak_title = method.steps[peak].step.title
    notes = ['A filled cell: the object is in memory during that step (the step numbers of the table above). The '
             f'most is held in step {peak + 1}, {html.escape(peak_title)} (bold). The sizes are estimates; objects '
             'are not measured one by one.']
    for phase, booked, at_once in method.phase_checks():
        if at_once < booked:
            notes.append(f"The estimate books {format_bytes(booked)} of graphics card arrays for the phase "
                         f"'{html.escape(phase)}' (the sum of its items); by these steps at most "
                         f'{format_bytes(at_once)} are held at once.')
    measured = []
    if flow.measured:
        booked = {phase: size for phase, size, _at_once in method.phase_checks()}
        for box in method.boxes:
            box_step = flow.step(box)
            for phase, record in box_step.measured_phases:
                if phase in booked:
                    measured.append(f"Measured in the run, phase '{html.escape(phase)}': it added at most "
                                    f"{format_bytes(record['measured_bytes'])} of graphics card arrays at once "
                                    f'(estimated {format_bytes(booked[phase])}).')
            if box_step.kind == 'solver' and box_step.reported_factor_bytes is not None:
                measured.append(f"Reported by the direct solver for the factors of '{html.escape(box_step.title)}': "
                                f'{format_bytes(box_step.reported_factor_bytes)} '
                                f'(estimated {format_bytes(box_step.factor_bytes)}).')
    loose = ''
    for title, entries in (('Memory of the features of this physics (not in the grid):', method.feature_memory),
                           ('Also booked for this physics, in no step of the list (not in the grid):',
                            method.stepless_memory)):
        if entries:
            loose += (f'<p class="note">{title}</p><ul>'
                      + ''.join(f'<li>{html.escape(entry.label)}: {format_bytes(entry.bytes)}, '
                                f'{html.escape(_held_where(flow, entry))}</li>' for _box, entry in entries)
                      + '</ul>')
    if method.unclaimed_time:
        loose += ('<p class="note">Run-time items of this physics in no step of the list:</p><ul>'
                  + ''.join(f'<li>{html.escape(entry.label)}: {format_seconds(entry.seconds)}</li>'
                            for _box, entry in method.unclaimed_time) + '</ul>')
    return ('<h4>In memory at the same time</h4><table class="items" width="100%" cellspacing="0">' + header
            + ''.join(rows) + '</table>' + ''.join(f'<p class="note">{note}</p>' for note in notes)
            + ''.join(f'<p style="color:{_MEASURED_COLOR}">{note}</p>' for note in measured) + loose)


def _memory_html(flow, step) -> str:
    """Items table grouped in blocks by kind (and phase), each with its sum; after a run Measured / Reported cells on
    the rows a counter matches: the held-from-the-build sum (this step's build stages), the sums of the phases the
    study measured (FlowStep.measured_phases) and the whole-model rows."""
    if not step.memory:
        return ''
    columns = 4 if flow.measured else 2
    rows = []

    def row(label, estimated, measured=None, reported=None, bold=False, small=''):
        text = f'<b>{html.escape(label)}</b>' if bold else html.escape(label)
        if small:
            text += f'<br><span class="small">{html.escape(small)}</span>'
        number = f'<b>{format_bytes(estimated)}</b>' if bold else format_bytes(estimated)
        cells = f'<td>{text}</td><td class="number">{number}</td>'
        if flow.measured:
            cells += (_measured_cell(format_bytes(measured) if measured is not None else '')
                      + f'<td class="number">{format_bytes(reported) if reported is not None else ""}</td>')
        rows.append(f'<tr>{cells}</tr>')

    for group, heading in MEMORY_GROUPS.items():
        entries = [entry for entry in step.memory if entry.group == group]
        phases = {}
        for entry in entries:
            phases.setdefault(entry.phase, []).append(entry)
        for phase, block in sorted(phases.items(), key=lambda item: -sum(entry.bytes for entry in item[1])):
            rows.append(f'<tr><td colspan="{columns}" style="background-color:#f3f5f8"><span class="small">'
                        f'{html.escape(heading.format(phase=phase))}</span></td></tr>')
            # whole-run factors: cuDSS's permanent bytes per solver of this physics (phase-bound ones also report
            # there, so only when the step books none of those); one factor and one figure: on the item itself
            factors = (step.reported_factors if group == 'external' and flow.measured
                       and not any(entry.group == 'external_transient' for entry in step.memory) else ())
            single = len(block) == 1 and len(factors) == 1
            for entry in sorted(block, key=lambda entry: -entry.bytes):
                row(entry.label, entry.bytes, reported=factors[0] if single else None,
                    small='reported: the memory cuDSS says the factor keeps' if single else '')
            measured, reported, small = None, None, ''
            if factors and not single:
                reported = sum(factors)
                small = f'reported: the memory cuDSS says its {len(factors)} factors keep'
            if group == 'kept':   # the build ledger: this step's pool change, comparable with this sum only
                measured = step.measured_bytes
                small = "measured: the memory change of this step's build stages" if measured is not None else ''
            elif group in ('transient', 'external_transient') and step.measured_phase(phase) is not None:
                record = step.measured_phase(phase)   # study.measured_phase around the phase's hook call
                if group == 'transient':
                    measured = record['measured_bytes']
                    small = 'measured: the most graphics card memory the phase added at once'
                    if record['unseen_bytes']:
                        small += (f"; it may also have reused up to {format_bytes(record['unseen_bytes'])} freed "
                                  'earlier, which this does not see')
                else:
                    reported = record['reported_external_bytes']
                    small = 'reported: the memory cuDSS says the factors made during the phase take'
            if len(block) > 1 or measured is not None or reported is not None:
                row('Sum', sum(entry.bytes for entry in block), measured=measured, reported=reported, bold=True,
                    small=small)
    for figure in flow.model_memory:   # whole-model counters, shown at the steps booking such items
        if any(entry.group in figure.groups for entry in step.memory):
            rows.append(f'<tr><td colspan="{columns}" style="background-color:#f3f5f8"><span class="small">'
                        'Whole model (every step together)</span></td></tr>')
            row(figure.title, figure.estimated, figure.measured, figure.reported, bold=True, small=figure.text)
    if flow.backend == 'cpu':
        held = [f'{format_bytes(step.peak_bytes)} main memory']
        note = '<p class="note">The model runs on the processor: these arrays are in main memory.</p>'
    else:
        card = step.pool_bytes + step.factor_bytes
        held = ([f'graphics card {format_bytes(card)}'] if card else []) + (
            [f'processor {format_bytes(step.host_bytes)}'] if step.host_bytes else [])
        note = ''
    if any(entry.phase for entry in step.memory):
        note += ('<p class="note">Phases of the run never overlap: the peak of this step counts its largest phase, '
                 'not their sum.</p>')
    if flow.measured:
        note += ('<p class="note">Items are not measured one by one: the sums are. Measured: counted by open_sol as '
                 'the run allocates. Reported: the direct solver\'s own figures for its factors, which it allocates '
                 'itself, so open_sol cannot measure them. Processor memory is not measured.</p>')
    header = '<tr><th>Item</th><th>Estimated</th>' + ('<th>Measured</th><th>Reported</th>' if flow.measured else '')
    return (f"<h4>Memory items ({html.escape(', '.join(held))} at this step's peak)</h4>"
            '<table class="items" width="100%" cellspacing="0">' + header + '</tr>' + ''.join(rows) + '</table>'
            + note)


def _study_rest_row(flow, rest) -> str:
    """Row (name, memory change, time taken) of the measured study time no solver timer covers
    (model.solve_flow _Builder.place_study_rest)."""
    seconds, estimated, repeats = rest
    why = ('the study time no solver timer covers: what the run-time items without a timer of their own are '
           "measured against (the physics' work in the study, the results)")
    if estimated:
        why += f'; estimated for the counts of this run: {format_seconds(estimated)}'
    if flow.repeat_noun and repeats:
        why += (f'; every {flow.repeat_noun}: '
                + ' / '.join(format_seconds(part) for _label, part in repeats))
    return (f'<tr><td>Rest of the study<br><span class="small">{html.escape(why)}</span></td>'
            + _measured_cell('—') + _measured_cell(format_seconds(seconds)) + '</tr>')


def _stages_html(flow, step) -> str:
    """Build stages of the memory ledger booked at the step (after a build of this model)."""
    if not flow.measured or not (step.measured_stages or step.measured_study_seconds is not None
                                 or step.study_rest is not None):
        return ''
    rows = ''.join(f'<tr><td>{html.escape(stage.owner)}</td>'
                   + _measured_cell(format_bytes(stage.bytes) if stage.bytes is not None else '—')
                   + _measured_cell(format_seconds(stage.seconds) if stage.seconds is not None else '—') + '</tr>'
                   for stage in step.measured_stages)
    if step.measured_study_seconds is not None:
        what = {'solver': "This job's solver timer",
                'physics_work': "This physics' own timers"}.get(step.kind, 'Timers of this step')
        why = 'what the run-time items below are measured against'
        if step.timed_estimate_seconds:
            why += f'; estimated for the counts of this run: {format_seconds(step.timed_estimate_seconds)}'
        if flow.repeat_noun and step.measured_study_repeats:
            why += (f'; every {flow.repeat_noun}: '
                    + ' / '.join(format_seconds(seconds) for _label, seconds in step.measured_study_repeats))
        rows += (f'<tr><td>{html.escape(what)}<br><span class="small">{html.escape(why)}</span></td>'
                 + _measured_cell('—') + _measured_cell(format_seconds(step.measured_study_seconds)) + '</tr>')
    if step.study_rest is not None:
        rows += _study_rest_row(flow, step.study_rest)
    note = (f'<p class="note">Times: the whole run, every {html.escape(flow.repeat_noun)} built and run '
            f'({html.escape(", ".join(flow.repeat_labels))}). Memory change: one build (the last).</p>'
            if flow.repeat_noun else '')
    return ('<h4>Measured</h4><table class="items" width="100%" cellspacing="0">'
            '<tr><th>Build stage / timer</th><th>Memory change</th><th>Time taken</th></tr>' + rows + '</table>' + note)


def _time_html(flow, step) -> str:
    if not step.time:
        return ''
    rows = []
    for entry in sorted(step.time, key=lambda entry: -entry.seconds):
        item = entry.item
        low, guess, high = item.counts()
        count = _units(guess, item.unit)
        spread = f'{item.count_kind}; {low:.3g} - {high:.3g}' if item.count_kind != 'exact' else item.count_kind
        if item.limit is not None:
            spread += f'; at most {item.limit:.4g}'
        ops = '<br>'.join(f'<code>{html.escape(op_text(op))}</code>' for op in item.ops) or '—'
        counter = '.'.join(str(part) for part in item.counter) if item.counter else ''
        per_unit = item.seconds_per_unit or 0.0
        if entry.repeats:   # the whole run: every pass's count, at their mean price per unit
            count = _units(entry.count, item.unit)
            per_unit = entry.seconds / entry.count if entry.count > 0 else per_unit
            parts = ' / '.join(f'{part:.4g}' for _label, part, _seconds in entry.repeats)
            spread = f'every {flow.repeat_noun}: {parts}; one {flow.repeat_noun}: {spread}'
        cells = (f'<tr><td>{html.escape(entry.label)}<br><span class="small">'
                 f'{html.escape(TIME_SOURCES.get(entry.source, entry.source))}'
                 + (f'<br>checked against summary {html.escape(counter)}' if counter else '') + '</span></td>'
                 f'<td class="number"><b>{format_seconds(entry.seconds)}</b></td>'
                 f'<td>{html.escape(count)} x {format_seconds(per_unit)}<br>'
                 f'<span class="small">{html.escape(spread)}</span></td>')
        if flow.measured:
            cells += _measured_cell(_measured_time_text(entry, flow.repeat_noun), number=False)
        rows.append(cells + f'<td>{ops}</td></tr>')
    header = ('<tr><th>Item</th><th>Estimated</th><th>Count x per unit</th>'
              + ('<th>Measured</th>' if flow.measured else '') + '<th>Operations per unit</th></tr>')
    note = ('<p class="note">time = count x time per unit; each unit costs the listed operations, priced on this '
            'computer\'s profile.'
            + (' Measured: the counted units of the run and its time, which is timed per solver timer (or the rest of '
               'the study), so each item gets its group\'s measured / estimated ratio. Build items are timed by the '
               'build stages (a mesh\'s by its own stage), output items by the run\'s wall time outside the build and '
               'the study.' if flow.measured else '')
            + (f' Estimated and measured times are the whole run: every {html.escape(flow.repeat_noun)} '
               f'({html.escape(", ".join(flow.repeat_labels))}) summed, the parts listed per item.'
               if flow.repeat_noun else '')
            + '</p>')
    return (f'<h4>Run-time items ({format_seconds(step.time_seconds)})</h4>' + note
            + '<table class="items" width="100%" cellspacing="0">' + header + ''.join(rows) + '</table>')


def _measured_time_text(entry, repeat_noun='') -> str:
    """Measured column of a time item: counted units (x their prediction), the group-scaled seconds (x the estimate's
    time per unit at the measured count) and, for a repeated study, each pass's count and seconds."""
    record = entry.measured
    if record is None:
        return '—'
    parts = []
    count = entry.measured_count
    if count is not None:
        ratio = record.get('count_ratio')
        parts.append(html.escape(_units(count, entry.item.unit))
                     + (f' <span class="small">(count x{ratio:.2g})</span>' if ratio is not None else ''))
    elif entry.item.counter:   # build / output items and run items without a counter are timed as a group only
        parts.append('<span class="small">count not recorded</span>')
    seconds = entry.measured_seconds
    if seconds is not None:
        ratio = record.get('unit_ratio')
        parts.append(f'<b>{format_seconds(seconds)}</b>'
                     + (f' <span class="small">(per unit x{ratio:.2g})</span>' if ratio is not None else ''))
    repeats = record.get('repeats') or ()
    if repeat_noun and repeats:
        counts = ' / '.join('—' if part is None else f'{part:.4g}' for _label, part, _seconds in repeats)
        times = ' / '.join('—' if part is None else format_seconds(part) for _label, _count, part in repeats)
        parts.append(f'<span class="small">every {html.escape(repeat_noun)}: '
                     + (f'{counts}; ' if count is not None else '') + f'{times}</span>')
    return '<br>'.join(parts)


def _table(rows) -> str:
    return ('<table class="facts" cellspacing="0" cellpadding="2">'
            + ''.join(f'<tr><td class="name">{html.escape(str(name))}</td>'
                      f'<td>{html.escape(str(value))}</td></tr>' for name, value in rows) + '</table>')
