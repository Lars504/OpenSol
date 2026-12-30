"""Solve flow window (Solvers > Show solve flow): the model.solve_flow chart of the document drawn as boxes and arrows,
and for the clicked step its solver choice, memory items and run-time items with the ops they are priced from. The
chart, its layout, texts and details HTML are app_state.flow_view (shared with the browser GUI); this module paints
them."""
import html
import math
import sys
import traceback

from PySide6 import QtCore, QtGui, QtWidgets

from ..app_state.flow_view import (BAR_TRACK_RGBA, BOX_RADIUS, DETAILS_CSS, INTRO, LOOP_COLOR, PADDING,
                                   PICTURE_MARGIN, SCENE_MARGIN, SELECTED_COLOR, SUBTEXT_COLOR, TAG_COLOR,
                                   TAG_POINTS, TEXT_COLOR, TEXT_POINTS, TITLE_POINTS, box_bars,
                                   document_flow, flow_layout, measured_inputs, overview_html, step_html)
from .forms import hint_label, rich_tooltip
from .helpers import ask_save_path

_REFRESH_DELAY_MS = 400
_PICTURE_SCALE = 2.0
_WHEEL_ZOOM_BASE = 1.0015 # zoom factor per wheel angle unit (120 units = one notch: about 20 %)
_CHART_MAX_SHARE = 0.5    # opening chart pane: the chart's width at 100 %, at most this share of the window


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
        layout.addWidget(hint_label(INTRO))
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
        self.details.document().setDefaultStyleSheet(DETAILS_CSS)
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
            bridge = self.bridge
            build_record, study_summary, self._measured_note = (
                measured_inputs(document, bridge.results_spec, bridge.last_build_summary, bridge.last_study_summary,
                                failed_run=bridge.failed_run)
                if bridge is not None else measured_inputs(document, None, None, None, available=False))
            self.flow = document_flow(document, build_record, study_summary)
            self._boxes = _draw_flow(self.scene, flow_layout(self.flow, document.spec))
            margin = SCENE_MARGIN
            self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-margin, -margin, margin, margin))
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
            self.details.setHtml(overview_html(self.flow, self._measured_note))
        else:
            self.details.setHtml(step_html(self.flow, self.flow.step(self._selected_key)))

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
        margin = PICTURE_MARGIN
        rect = self.scene.itemsBoundingRect().adjusted(-margin, -margin, margin, margin)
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


def _qrect(rect) -> QtCore.QRectF:
    return QtCore.QRectF(rect.x, rect.y, rect.width, rect.height)


class _StepBox(QtWidgets.QGraphicsPathItem):
    """Rounded, selectable box of one flow_view.FlowBox that paints its own texts (kind tag, title, subtitle, estimate
    line, each one elided line) and its memory / time bars; no Qt selection outline: a thicker blue border instead."""

    def __init__(self, box):
        super().__init__()
        self.key = box.key
        self._box = box
        self._rect = _qrect(box.rect)
        self._border = QtGui.QColor(box.border)
        path = QtGui.QPainterPath()
        path.addRoundedRect(self._rect, BOX_RADIUS, BOX_RADIUS)
        self.setPath(path)
        self.setBrush(QtGui.QColor(box.fill))
        self._set_border(False)
        self.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)

    def _set_border(self, selected):
        pen = QtGui.QPen(QtGui.QColor(SELECTED_COLOR) if selected else self._border, 3.0 if selected else 1.3)
        self.setPen(pen)

    def itemChange(self, change, value):
        if change == QtWidgets.QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self._set_border(bool(value))
        return super().itemChange(change, value)

    def paint(self, painter, option, widget=None):
        option = QtWidgets.QStyleOptionGraphicsItem(option)
        option.state = option.state & ~QtWidgets.QStyle.StateFlag.State_Selected
        super().paint(painter, option, widget)
        box, rect = self._box, self._rect
        left, width = rect.left() + PADDING, rect.width() - 2.0 * PADDING
        painter.save()
        try:
            painter.setClipRect(rect.adjusted(1.0, 1.0, -1.0, -1.0))
            tag_font, title_font, text_font = _box_fonts()
            tag_metrics = QtGui.QFontMetricsF(tag_font)
            title_metrics = QtGui.QFontMetricsF(title_font)
            baseline = rect.top() + PADDING - 2.0 + title_metrics.ascent()
            tag_width = tag_metrics.horizontalAdvance(box.tag)
            painter.setFont(tag_font)
            painter.setPen(QtGui.QColor(TAG_COLOR))
            painter.drawText(QtCore.QPointF(rect.right() - PADDING - tag_width, baseline), box.tag)
            painter.setFont(title_font)
            painter.setPen(QtGui.QColor(TEXT_COLOR))
            painter.drawText(QtCore.QPointF(left, baseline), _elided(box.title, title_font, width - tag_width - 8.0))
            text_metrics = QtGui.QFontMetricsF(text_font)
            painter.setFont(text_font)
            painter.setPen(QtGui.QColor(SUBTEXT_COLOR))
            for text, color in ((box.subtitle, SUBTEXT_COLOR), (box.estimate, SUBTEXT_COLOR),
                                (box.measured, box.measured_color)):
                baseline += text_metrics.lineSpacing() + 1.0
                if text:
                    painter.setPen(QtGui.QColor(color))
                    painter.drawText(QtCore.QPointF(left, baseline), _elided(text, text_font, width))
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            for track, bar, color in box_bars(box):
                painter.setBrush(QtGui.QColor(*BAR_TRACK_RGBA))
                painter.drawRect(_qrect(track))
                painter.setBrush(QtGui.QColor(color))
                painter.drawRect(_qrect(bar))
        finally:
            painter.restore()


_FONTS = []


def _box_fonts():
    """(tag, title, text) QFonts of the box texts, made once (after the QApplication exists)."""
    if not _FONTS:
        tag, title, text = QtGui.QFont(), QtGui.QFont(), QtGui.QFont()
        tag.setPointSizeF(TAG_POINTS)
        tag.setWeight(QtGui.QFont.Weight.DemiBold)
        tag.setLetterSpacing(QtGui.QFont.SpacingType.PercentageSpacing, 108.0)
        title.setPointSizeF(TITLE_POINTS)
        title.setWeight(QtGui.QFont.Weight.DemiBold)
        text.setPointSizeF(TEXT_POINTS)
        _FONTS.extend((tag, title, text))
    return tuple(_FONTS)


def _elided(text, font, width) -> str:
    return QtGui.QFontMetricsF(font).elidedText(text, QtCore.Qt.TextElideMode.ElideRight, max(width, 0.0))


# --- drawing (the layout: app_state.flow_view.flow_layout) ----------------------------------------------------------

def _point(xy) -> QtCore.QPointF:
    return QtCore.QPointF(*xy)


def _draw_flow(scene, layout) -> dict:
    """Draw arrows, coupling links, brackets and step boxes; returns {step key: _StepBox}."""
    for curve in layout.arrows + layout.links:
        _draw_curve(scene, curve)
    for bracket in layout.brackets:
        _draw_bracket(scene, bracket)
    boxes = {}
    for box in layout.boxes:
        item = _StepBox(box)
        item.setZValue(2)
        item.setToolTip(rich_tooltip(*box.tooltip))
        scene.addItem(item)
        boxes[box.key] = item
    return boxes


def _draw_curve(scene, curve):
    """A step arrow (under the boxes) or a dashed coupling link with its label (over them)."""
    pen = QtGui.QPen(QtGui.QColor(curve.color), curve.width,
                     QtCore.Qt.PenStyle.DashLine if curve.dashed else QtCore.Qt.PenStyle.SolidLine)
    start, first, second, end = (_point(xy) for xy in curve.points)
    path = QtGui.QPainterPath(start)
    path.cubicTo(first, second, end)
    scene.addPath(path, pen).setZValue(3 if curve.dashed else 1)
    _arrow_head(scene, curve.head, pen.color())
    if curve.label:
        font = QtGui.QFont()
        font.setPointSizeF(TEXT_POINTS)
        text = scene.addSimpleText(curve.label, font)
        text.setBrush(QtGui.QColor(curve.color))
        text.setPos(curve.label_anchor[0] - 0.5 * text.boundingRect().width(), curve.label_anchor[1])
        text.setZValue(3)


def _draw_bracket(scene, bracket):
    """Bracket, an arrow back up and its title turned to read downwards."""
    pen = QtGui.QPen(QtGui.QColor(LOOP_COLOR), 1.6)
    path = QtGui.QPainterPath(_point(bracket.points[0]))
    for xy in bracket.points[1:]:
        path.lineTo(_point(xy))
    item = scene.addPath(path, pen)
    item.setToolTip(rich_tooltip(f'{bracket.title}: {bracket.text}'))
    _arrow_head(scene, bracket.head, pen.color())
    font = QtGui.QFont()
    font.setPointSizeF(TEXT_POINTS)
    text = scene.addSimpleText(bracket.title, font)
    text.setBrush(QtGui.QColor(LOOP_COLOR))
    text.setRotation(90.0)
    text.setPos(bracket.title_anchor[0] + text.boundingRect().height(), bracket.title_anchor[1])
    text.setToolTip(rich_tooltip(f'{bracket.title}: {bracket.text}'))


def _arrow_head(scene, head, color):
    """Filled triangle (flow_view.arrow_head)."""
    polygon = QtGui.QPolygonF([_point(xy) for xy in head])
    item = scene.addPolygon(polygon, QtGui.QPen(QtCore.Qt.PenStyle.NoPen), QtGui.QBrush(color))
    item.setZValue(3)
